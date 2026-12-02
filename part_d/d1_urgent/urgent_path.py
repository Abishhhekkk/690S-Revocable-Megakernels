"""D1: pre-compiled urgent-request kernel, launched after the background kernel yields.

    python d1_urgent/urgent_path.py compile --cache kernel_cache --k-list 16 32 48
    python d1_urgent/urgent_path.py run     --cache kernel_cache --k-list 16 32 48

Checks:
  T0  kernels generate the full output; background output is deterministic
  T1  urgent kernel loads from cache
  T2  background and urgent kernels resident in one process
  T3  urgent kernel shares the weights (no extra weight memory)
  T4  repeated yield -> urgent run -> resume at random points
        T4a background output identical to an uninterrupted run, on the requests that are
            identical across all uninterrupted runs (MPK batch > 1 is nondeterministic by itself)
        T4b urgent outputs after a yield diverge no more often than urgent alone
            (the batch-1 kernel flips a near-tie token in ~2% of runs regardless)
  T5  timings: yield, urgent run, resume, background overhead
  T6  urgent kernel with fewer workers (one process per variant): latency vs SM count
"""
import argparse
import collections
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from common.mpk_runner import (GB, PADDED_VOCAB, KernelCfg, MPKKernel, allocate_kv_cache,  # noqa: E402
                               check_patched_mpk, kernel_dir, load_shared, mem)

BG_PROMPT = "."                              # as in run_batch_perf.py
URGENT_PROMPT = "The capital of France is"   # differs from BG_PROMPT so KV mix-ups show


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=a.urgent_batch, batch_tokens=max(a.urgent_batch, 8),
                   max_seq=a.urgent_seq)
    variants = []
    for w in a.k_list:
        check_worker_count(w)
        sched_sms = -(-w // 8)                  # MPK on A100: 96 workers : 12 scheduler SMs
        variants.append(KernelCfg(f"urgent_w{w}", batch=a.urgent_batch,
                                  batch_tokens=max(a.urgent_batch, 8), max_seq=a.urgent_seq,
                                  num_workers=w, num_schedulers=4 * sched_sms))
    return bg, ur, variants


def check_worker_count(w):
    """The LM head (153600 rows) and argmax are split evenly over the workers; each share
    must be a multiple of 64 rows, otherwise the kernel faults with 'misaligned address'."""
    ok = PADDED_VOCAB % w == 0 and (PADDED_VOCAB // w) % 64 == 0
    if not ok:
        good = [x for x in range(8, 97) if PADDED_VOCAB % x == 0 and (PADDED_VOCAB // x) % 64 == 0]
        sys.exit(f"--k-list: {w} workers does not split the LM head into 64-row tiles. Valid: {good}")


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return bool(ok)


def stats(xs):
    if not xs:
        return {}
    s = sorted(xs)
    return dict(n=len(s), mean=statistics.mean(s), p50=s[len(s) // 2],
                p90=s[min(len(s) - 1, int(0.9 * len(s)))], max=s[-1])


# ----------------------------------------------------------------------------- compile
def cmd_compile(a):
    check_patched_mpk()
    bg, ur, variants = cfgs(a)
    shared = load_shared(a.model, bg)
    report = {}
    todo = ([bg] if not a.skip_bg else []) + [ur] + variants
    for cfg in todo:
        out = kernel_dir(a.cache, cfg, a.model)
        done_marker = os.path.join(out, "COMPILED_OK")
        if os.path.exists(done_marker) and not a.force:
            print(f"=== {cfg.name}: already compiled in {out}, skipping (--force to rebuild)", flush=True)
            continue
        kv = None if cfg.name == "background" else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv)
        print(f"\n=== compiling {cfg.name}: batch={cfg.batch} seq={cfg.max_seq} "
              f"workers={k.num_workers} schedulers={k.num_schedulers} -> {out}", flush=True)
        k.compile(out)
        report[cfg.name] = dict(cfg=vars(cfg), num_workers=k.num_workers,
                                num_schedulers=k.num_schedulers, compile_s=k.timings["compile_s"])
        print(f"    compile time: {k.timings['compile_s']:.1f} s", flush=True)
        k.finalize()
        with open(done_marker, "w") as f:      # written only after a complete compile
            f.write(f"{k.timings['compile_s']:.1f}\n")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    old = json.load(open(a.out)) if os.path.exists(a.out) else {}
    old.update(report)                     # keep timings of kernels compiled in earlier runs
    with open(a.out, "w") as f:
        json.dump(old, f, indent=2)
    print(f"\nwrote {a.out}")


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    rng = random.Random(a.seed)
    R = dict(config=vars(a), gpu=torch.cuda.get_device_name(0), mem=[], checks={})
    R["patched_mpk"] = check_patched_mpk()
    if not R["patched_mpk"]:
        sys.exit("This MPK has no yield API. Use the patched tree (mpk/setup_mpk.sh).")
    bg_cfg, ur_cfg, variants = cfgs(a)
    R["mem"].append(mem("start (CUDA context)"))

    # ---- setup: weights once, then the two kernels -----------------------------------
    shared = load_shared(a.model, bg_cfg)
    R["load_model_s"] = shared.timings["load_model_s"]
    R["mem"].append(mem("weights + background KV"))
    w_gb = sum(p.numel() * p.element_size() for p in shared.model.parameters()) / GB
    R["weights_gb"] = w_gb

    bg = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    R["mem"].append(mem("background kernel loaded"))

    ur_pool, ur_kv = allocate_kv_cache(shared, ur_cfg)
    R["urgent_kv_gb"] = ur_pool.numel() * ur_pool.element_size() / GB
    before_ur = torch.cuda.memory_allocated() / GB
    ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
    R["mem"].append(mem("urgent KV + kernel loaded (both resident)"))
    added = torch.cuda.memory_allocated() / GB - before_ur

    R["checks"]["T1_fast_load"] = check("T1 urgent kernel loads from cache",
                                        ur.timings["load_s"] < 60, f"({ur.timings['load_s']:.2f} s)")
    R["checks"]["T2_coexist"] = check("T2 both kernels resident in one process", True,
                                      f"(device used {R['mem'][-1]['device_used_gb']:.2f} GB)")
    R["checks"]["T3_shared_weights"] = check(
        "T3 urgent kernel did not copy weights", added < 0.5 * w_gb,
        f"(urgent kernel added {added:.2f} GB; weights are {w_gb:.2f} GB)")

    # ---- references ------------------------------------------------------------------
    ur.set_prompts([URGENT_PROMPT]); ur.run()                  # warm-up
    ur_warm = ur.outputs()
    # Background references. MPK at batch > 1 is not deterministic even without yields
    # (some requests differ between uninterrupted runs), so T4a checks bit-exactness only on
    # requests that were identical in every uninterrupted run.
    bg.set_prompts([BG_PROMPT]); bg.run()                      # warm-up
    bg_runs, bg_ms = [bg.outputs()], []
    for _ in range(a.bg_ref_runs):
        bg.set_prompts([BG_PROMPT]); bg_ms.append(bg.run())
        bg_runs.append(bg.outputs())
    bg_ref, t_bg_ref = bg_runs[-1], statistics.median(bg_ms)
    det_rows = [r for r in range(len(bg_ref)) if all(o[r] == bg_ref[r] for o in bg_runs)]
    nondet_rows = [r for r in range(len(bg_ref)) if r not in det_rows]
    # The batch-1 kernel is not bit-deterministic (near-tie tokens flip in ~2% of runs),
    # so the reference is the most common output over many alone runs.
    ur_ms_alone, alone_outs = [], []
    for _ in range(a.alone_runs):
        ur.set_prompts([URGENT_PROMPT]); ur_ms_alone.append(ur.run())
        alone_outs.append(ur.outputs())
    ur_ref = json.loads(collections.Counter(json.dumps(o) for o in alone_outs).most_common(1)[0][0])
    alone_div = [first_diff(o[0], ur_ref[0]) for o in alone_outs if o != ur_ref]
    print(f"background alone: {t_bg_ref:.1f} ms for {len(bg_ref[0])} tokens/request")
    print(f"urgent alone:     {statistics.median(ur_ms_alone):.1f} ms, says: {ur.text(0)[:80]!r}")

    # T0: guard against T4 comparing empty outputs.
    got = [len(o) for o in bg_ref] + [len(ur_ref[0])]
    want = bg.expected_tokens() + ur.expected_tokens()[:1]
    R["checks"]["T0a_generates"] = check(
        "T0a kernels generate the full output", got == want and min(got) > 0,
        f"(tokens per request: got {got[0]}/{want[0]} background, {got[-1]}/{want[-1]} urgent)")
    R["bg_deterministic_rows"], R["bg_nondeterministic_rows"] = det_rows, nondet_rows
    R["checks"]["T0b_deterministic"] = check(
        "T0b background: some requests are identical across uninterrupted runs", len(det_rows) > 0,
        f"({len(det_rows)}/{len(bg_ref)} requests identical over {len(bg_runs)} runs; "
        f"nondeterministic without yields: {nondet_rows})")
    R["urgent_alone_divergence"] = dict(runs=len(alone_outs), diverged=len(alone_div),
                                        first_diff_positions=sorted(alone_div))
    print(f"     urgent alone: {len(alone_div)}/{len(alone_outs)} runs differ from the most common "
          f"output (first-diff tokens {sorted(alone_div)}) - MPK baseline, reported, not required to be 0")
    if not R["checks"]["T0a_generates"]:
        ur.finalize(); bg.finalize()
        save(a.out, R)
        sys.exit("T0a failed: kernels do not generate tokens, so T4/T5 would be meaningless. Stopping.")

    # ---- T4: launch-on-yield, repeated ------------------------------------------------
    trials = []
    bg_ok = ur_ok = True
    for t in range(a.trials):
        bg.set_prompts([BG_PROMPT])
        ur.set_prompts([URGENT_PROMPT])          # staged before the urgent arrival
        t_start = time.perf_counter()
        bg.launch()
        events = []
        for y in range(a.yields_per_trial):
            time.sleep(rng.uniform(a.gap_ms[0], a.gap_ms[1]) / 1000.0)
            t_arrive = time.perf_counter()
            yielded, y_ms = bg.yield_now()
            if not yielded:                      # background already finished
                break
            t_freed = time.perf_counter()
            u_ms = ur.run()                      # urgent on the freed GPU
            t_udone = time.perf_counter()
            u_out = ur.outputs()
            same_u = u_out == ur_ref
            ur_ok &= same_u
            u_div = None if same_u else first_diff(u_out[0], ur_ref[0])
            ur.set_prompts([URGENT_PROMPT])      # stage the next urgent request
            r_ms = bg.resume()
            events.append(dict(yield_ms=y_ms, urgent_ms=u_ms,
                               arrival_to_urgent_done_ms=(t_udone - t_arrive) * 1000,
                               resume_call_ms=r_ms, urgent_same=same_u, urgent_first_diff=u_div,
                               t_into_bg_ms=(t_arrive - t_start) * 1000))
        bg.wait()
        t_total = (time.perf_counter() - t_start) * 1000
        out = bg.outputs()
        same_bg = all(out[r] == bg_ref[r] for r in det_rows)
        nondet_diff = [r for r in nondet_rows if out[r] != bg_ref[r]]
        bg_ok &= same_bg
        urgent_time = sum(e["urgent_ms"] for e in events)
        trials.append(dict(trial=t, yields=len(events), bg_same=same_bg,
                           nondet_rows_differing=nondet_diff, bg_total_ms=t_total,
                           bg_only_ms=t_total - urgent_time,
                           bg_overhead_ms=t_total - urgent_time - t_bg_ref, events=events))
        print(f"  trial {t}: {len(events)} yields, deterministic requests identical={same_bg} "
              f"(nondeterministic ones differing: {nondet_diff}), "
              f"bg overhead {trials[-1]['bg_overhead_ms']:+.1f} ms", flush=True)

    n_y = sum(tr["yields"] for tr in trials)
    R["checks"]["T4a_bg_identical"] = check(
        "T4a background output identical after repeated yields", bg_ok and n_y > 0 and det_rows,
        f"({n_y} yields over {len(trials)} runs; checked requests {det_rows})")
    y_div = [e["urgent_first_diff"] for tr in trials for e in tr["events"] if not e["urgent_same"]]
    p = fisher_one_sided(len(alone_div), len(alone_outs), len(y_div), max(1, n_y))
    R["urgent_yield_divergence"] = dict(runs=n_y, diverged=len(y_div), first_diff_positions=sorted(y_div),
                                        fisher_p_yield_worse=p)
    R["checks"]["T4b_urgent_not_worse"] = check(
        "T4b urgent output after yield diverges no more often than alone", p >= 0.05,
        f"(after yield {len(y_div)}/{n_y} at tokens {sorted(y_div)}; alone {len(alone_div)}/{len(alone_outs)}; "
        f"Fisher p={p:.3f})")

    ev = [e for tr in trials for e in tr["events"]]
    R["T5"] = dict(
        yield_ms=stats([e["yield_ms"] for e in ev]),
        urgent_run_ms=stats([e["urgent_ms"] for e in ev]),
        urgent_alone_ms=stats(ur_ms_alone),
        arrival_to_urgent_done_ms=stats([e["arrival_to_urgent_done_ms"] for e in ev]),
        resume_call_ms=stats([e["resume_call_ms"] for e in ev]),
        prepare_next_urgent_ms=stats(ur.timings.get("reset_ms", [])),
        prepare_background_ms=stats(bg.timings.get("reset_ms", [])),
        bg_overhead_per_yield_ms=(sum(tr["bg_overhead_ms"] for tr in trials) / n_y) if n_y else None,
        bg_overhead_per_yield_median_ms=statistics.median(
            [tr["bg_overhead_ms"] / tr["yields"] for tr in trials if tr["yields"]]) if n_y else None,
        bg_alone_ms=t_bg_ref, urgent_tokens=len(ur_ref[0]),
        bg_step_ms=t_bg_ref / max(1, len(bg_ref[0])))
    T5 = R["T5"]
    print("\nT5 timings (ms)            mean     p50     p90     max")
    for k in ("yield_ms", "urgent_run_ms", "urgent_alone_ms", "arrival_to_urgent_done_ms",
              "resume_call_ms", "prepare_next_urgent_ms"):
        s = T5[k]
        if s:
            print(f"   {k:26s} {s['mean']:7.2f} {s['p50']:7.2f} {s['p90']:7.2f} {s['max']:7.2f}")
    if n_y:
        print(f"   background overhead per yield: mean {T5['bg_overhead_per_yield_ms']:.2f} ms, "
              f"median over trials {T5['bg_overhead_per_yield_median_ms']:.2f} ms")
    R["trials"] = trials

    # ---- summary, saved before T6 -----------------------------------------------------
    full_ms = statistics.median(ur_ms_alone)
    R["urgent_ref_tokens"] = ur_ref[0]
    R["urgent_full_ms"] = full_ms
    print("\nCost-model inputs:")
    if T5.get("yield_ms"):
        print(f"  full_yield.drain_ms + exit_ms ~ {T5['yield_ms']['mean']:.2f}  (p90 {T5['yield_ms']['p90']:.2f})")
    print(f"  urgent: {full_ms:.1f} ms for {len(ur_ref[0])} tokens  "
          f"-> decode_ms_per_token ~ {full_ms/max(1, len(ur_ref[0])):.2f}")
    print(f"  background.step_ms ~ {T5['bg_step_ms']:.2f}")
    R["all_pass"] = all(R["checks"].values())
    R["variants"] = {}
    ur.finalize(); bg.finalize()
    save(a.out, R)
    print(f"\nwrote {a.out}   T1-T5 all checks passed: {R['all_pass']}")

    # ---- T6: urgent kernel on fewer workers, one process per variant -------------------
    # A device fault invalidates the CUDA context, so each variant runs in a subprocess.
    del ur, bg, ur_pool, ur_kv, shared
    torch.cuda.empty_cache()
    for v in variants:
        if not os.path.isdir(kernel_dir(a.cache, v, a.model)):
            print(f"skip {v.name}: not compiled")
            continue
        if a.t6_inprocess:                       # used by the CPU fake-MPK test
            cmd_variant(a, v.name)
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "variant", "--name", v.name,
               "--model", a.model, "--cache", a.cache, "--out", a.out,
               "--urgent-batch", str(a.urgent_batch), "--urgent-seq", str(a.urgent_seq),
               "--bg-batch", str(a.bg_batch), "--bg-seq", str(a.bg_seq),
               "--k-list", *[str(k) for k in a.k_list]]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            R = json.load(open(a.out))
            R["variants"][v.name] = dict(crashed=True, returncode=rc)
            save(a.out, R)
            print(f"T6 {v.name}: CRASHED (exit {rc}); other results are kept")
    R = json.load(open(a.out))
    pts = [(d["sms"], d["run_ms"]) for d in R["variants"].values() if not d.get("crashed")]
    if pts:
        N = torch.cuda.get_device_properties(0).multi_processor_count
        alphas = [math.log(t / full_ms) / math.log(N / k) for k, t in pts if k < N and t > full_ms]
        if alphas:
            R["sm_scaling_alpha"] = sum(alphas) / len(alphas)
            print(f"   fitted sm_scaling_alpha = {R['sm_scaling_alpha']:.2f}")
    save(a.out, R)
    print(f"\nwrote {a.out}")


def first_diff(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def fisher_one_sided(a, n1, b, n2):
    """P(>= b divergences in condition 2 by chance, given the totals)."""
    from math import comb
    K, N = a + b, n1 + n2
    return sum(comb(n2, k) * comb(n1, K - k) / comb(N, K) for k in range(b, min(K, n2) + 1))


def save(path, R):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(R, f, indent=2, default=str)


def cmd_variant(a, name=None):
    """T6 for ONE variant: urgent kernel on fewer workers. Appends to the run JSON."""
    name = name or a.name
    bg_cfg, ur_cfg, variants = cfgs(a)
    v = next(x for x in variants if x.name == name)
    R = json.load(open(a.out))
    ref, full_ms = R["urgent_ref_tokens"], R["urgent_full_ms"]
    tiny = KernelCfg("bg_tiny", batch=1, batch_tokens=8, max_seq=ur_cfg.max_seq)
    shared = load_shared(a.model, tiny)
    _, kv = allocate_kv_cache(shared, v)
    kk = MPKKernel(shared, v, kv).load(kernel_dir(a.cache, v, a.model))
    kk.set_prompts([URGENT_PROMPT]); kk.run()
    ts = []
    for _ in range(3):
        kk.set_prompts([URGENT_PROMPT]); ts.append(kk.run())
    t_k = statistics.median(ts)
    sms = kk.num_workers + kk.num_schedulers // 4
    same = kk.outputs()[0] == ref
    kk.finalize()
    R = json.load(open(a.out))
    R["variants"][v.name] = dict(workers=kk.num_workers, sms=sms, run_ms=t_k,
                                 slowdown=t_k / full_ms, same_output=same)
    save(a.out, R)
    print(f"T6 {v.name}: {kk.num_workers} workers on {sms} SMs -> {t_k:.1f} ms "
          f"({t_k/full_ms:.2f}x of full GPU), same output: {same}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "run", "variant"])
    ap.add_argument("--name", default=None, help="variant: which urgent_wN kernel")
    ap.add_argument("--t6-inprocess", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default="kernel_cache")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-seq", type=int, default=512)
    ap.add_argument("--urgent-batch", type=int, default=1)
    ap.add_argument("--urgent-seq", type=int, default=64,
                    help="urgent request length (prompt + output tokens)")
    ap.add_argument("--k-list", type=int, nargs="*", default=[],
                    help="T6: urgent kernels with this many WORKERS, e.g. 16 32 48 (must split "
                         "the LM head into 64-row tiles)")
    ap.add_argument("--skip-bg", action="store_true", help="compile only urgent kernels")
    ap.add_argument("--force", action="store_true", help="recompile even if already compiled")
    ap.add_argument("--trials", type=int, default=5, help="background runs with yields")
    ap.add_argument("--yields-per-trial", type=int, default=4)
    ap.add_argument("--gap-ms", type=float, nargs=2, default=[50, 400],
                    help="random wait before each urgent arrival")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alone-runs", type=int, default=40, help="urgent-alone baseline runs")
    ap.add_argument("--bg-ref-runs", type=int, default=4,
                    help="uninterrupted background runs (after warm-up) that define the reference")
    a = ap.parse_args()
    a.out = a.out or f"results/d1_{'compile' if a.cmd == 'compile' else 'run'}.json"
    {"compile": cmd_compile, "run": cmd_run, "variant": cmd_variant}[a.cmd](a)


if __name__ == "__main__":
    main()
