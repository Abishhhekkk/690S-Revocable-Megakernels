"""Partial yield on MPK (drain version): release some background workers, run the urgent
request on the freed SMs while the background keeps decoding, then restore.

Needs MPK with patch 0005 (PersistentKernel.release_workers / partial_yield). The
background runs 96 workers under 48 schedulers (2 each); a scheduler keeps at least one
worker, so at most 48 workers can be released. Releasing worker 2s+1 takes one from
each of the first K schedulers.

    python e2e/partial_yield.py compile --cache results/kernel_cache_py
    python e2e/partial_yield.py run --cache results/kernel_cache_py --out py.json

Checks (background outputs compared on rows that are deterministic across reference runs):
  P1  release, run to completion with the remaining workers       -> identical outputs
  P2  release, then full yield + resume with all workers (restore) -> identical outputs
  P3  release, urgent kernel on the freed SMs, restore             -> both outputs identical
  and, for comparison, F: full task-boundary yield + full-GPU urgent kernel + resume.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "part_d"))
import torch  # noqa: E402
from common.mpk_runner import (KernelCfg, MPKKernel, allocate_kv_cache,  # noqa: E402
                               check_patched_mpk, kernel_dir, load_shared)

TEXT = ("Item {i}: the quick brown fox jumps over the lazy dog while the committee reviews "
        "the quarterly report on infrastructure spending. ")


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    w = a.urgent_workers
    ur_small = KernelCfg(f"urgent_w{w}", batch=1, batch_tokens=8, max_seq=a.urgent_seq,
                         num_workers=w, num_schedulers=4 * -(-w // 8))
    return bg, ur, ur_small


def prompt_ids(tok, n, salt):
    return tok("".join(TEXT.format(i=salt * 1000 + i) for i in range(n // 8 + 4))).input_ids[:n]


def stage(k, rows):
    k.tokens.zero_()
    for r, ids in enumerate(rows):
        k.tokens[r, :len(ids)] = torch.tensor(ids, device="cuda")
    k.prompt_lengths.copy_(torch.tensor([len(x) for x in rows], dtype=torch.int32))
    k.step.zero_()
    k.reset_requests()


def cmd_compile(a):
    check_patched_mpk()
    shared = load_shared(a.model, cfgs(a)[0])
    for cfg in cfgs(a)[:1 if a.bg_only else None]:
        out = kernel_dir(a.cache, cfg, a.model)
        if os.path.exists(os.path.join(out, "COMPILED_OK")):
            print(f"{cfg.name}: cached in {out}")
            continue
        kv = None if cfg.name == "background" else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv).compile(out)
        print(f"{cfg.name}: compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
        k.finalize()
        open(os.path.join(out, "COMPILED_OK"), "w").close()


class Bg:
    """Background kernel driven on its own stream, so nothing on the default stream (the
    urgent kernel's request reset, prompt copies) waits for it."""

    def __init__(self, k):
        self.k, self.s, self.ev = k, torch.cuda.Stream(), None

    def _mark(self):
        self.ev = torch.cuda.Event()
        self.ev.record(self.s)

    def launch(self):
        with torch.cuda.stream(self.s):
            self.k.launch()
            self._mark()

    def resume(self):
        with torch.cuda.stream(self.s):
            self.k.mpk.resume()
            self._mark()

    def done(self):
        return self.ev.query()

    def tokens_so_far(self):
        # Copy to the host first: a GPU reduction would need a free SM, and while a
        # persistent kernel holds them all it would wait for that kernel to finish.
        st, pl = self.k.step.cpu(), self.k.prompt_lengths.cpu()
        return int((st - pl).clamp(min=0).sum())


def check_rows(out, ref, det_rows):
    bad = [r for r in det_rows if out[r] != ref[r]]
    return dict(identical=not bad, differing_det_rows=bad,
                differing_nondet_rows=[r for r in range(len(out)) if r not in det_rows and out[r] != ref[r]])


def cmd_bench(a):
    """Background alone, back to back. Run with MPK_PARTIAL_YIELD=0 and =1 for the A/B."""
    bg_cfg = cfgs(a)[0]
    shared = load_shared(a.model, bg_cfg)
    bgk = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    rows = [prompt_ids(shared.tokenizer, a.bg_prompt, 100 + r) for r in range(bg_cfg.batch)]
    bg = Bg(bgk)
    ms = []
    for i in range(a.trials + 1):
        stage(bgk, rows)
        t0 = time.perf_counter()
        bg.launch()
        bgk.wait()
        if i:
            ms.append((time.perf_counter() - t0) * 1000)
    toks = sum(len(o) for o in bgk.outputs())
    S = dict(partial_yield=os.environ.get("MPK_PARTIAL_YIELD", "1"), runs=len(ms),
             ms_median=statistics.median(ms), ms_min=min(ms), ms_max=max(ms),
             tok_s_median=toks / statistics.median(ms) * 1000)
    print("RESULT " + json.dumps(S))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=S, ms=ms), f, indent=1)
    bgk.finalize()


def cmd_run(a):
    check_patched_mpk()
    bg_cfg, ur_cfg, small_cfg = cfgs(a)
    shared = load_shared(a.model, bg_cfg)
    tok = shared.tokenizer
    bgk = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    urk = MPKKernel(shared, ur_cfg, allocate_kv_cache(shared, ur_cfg)[1]).load(
        kernel_dir(a.cache, ur_cfg, a.model))
    smk = MPKKernel(shared, small_cfg, allocate_kv_cache(shared, small_cfg)[1]).load(
        kernel_dir(a.cache, small_cfg, a.model))
    if not hasattr(bgk.mpk, "partial_yield") or bgk.mpk.request_worker_release_func is None:
        sys.exit("this MPK build has no partial yield (patch 0005)")
    nw = bgk.num_workers
    K = a.release
    release_ids = [2 * s + 1 for s in range(K)]
    assert bgk.num_schedulers * 2 == nw and K <= bgk.num_schedulers, "expects 2 workers per scheduler"
    print(f"background {nw} workers / {bgk.num_schedulers} schedulers; release {K}; "
          f"urgent on freed SMs: {smk.num_workers} workers / {smk.num_schedulers} schedulers")

    bg_rows = [prompt_ids(tok, a.bg_prompt, 100 + r) for r in range(bg_cfg.batch)]
    ur_rows = [prompt_ids(tok, a.urgent_prompt, 7)]
    bg = Bg(bgk)
    R = dict(args=vars(a), release_ids=release_ids)

    def bg_alone():
        stage(bgk, bg_rows)
        t0 = time.perf_counter()
        bg.launch()
        bgk.wait()
        return (time.perf_counter() - t0) * 1000, bgk.outputs()

    def urgent_alone(k):
        stage(k, ur_rows)
        return k.run(), k.outputs()

    # references -------------------------------------------------------------------------
    bg_alone()                                                      # warm-up
    bg.tokens_so_far()        # load these torch kernels now: lazy module loading while a
                              # persistent kernel runs would block until it finishes
    refs = [bg_alone() for _ in range(a.ref_runs)]
    ref = refs[0][1]
    det_rows = [r for r in range(bg_cfg.batch) if all(o[r] == ref[r] for _, o in refs)]
    bg_ms = statistics.median(t for t, _ in refs)
    bg_tokens = sum(len(o) for o in ref)
    R["bg_alone_ms"] = bg_ms
    R["bg_alone_tok_s"] = bg_tokens / bg_ms * 1000
    R["det_rows"] = det_rows
    print(f"background alone: {bg_ms:.0f} ms, {R['bg_alone_tok_s']:.0f} tok/s; "
          f"deterministic rows {len(det_rows)}/{bg_cfg.batch}")
    for name, k in (("urgent_full", urk), ("urgent_small", smk)):
        urgent_alone(k)                                             # warm-up
        runs = [urgent_alone(k) for _ in range(3)]
        R[f"{name}_alone_ms"] = statistics.median(t for t, _ in runs)
        R[f"{name}_ref"] = runs[0][1]
        R[f"{name}_deterministic"] = all(o == runs[0][1] for _, o in runs)
        print(f"{name} alone ({k.num_workers} workers): {R[f'{name}_alone_ms']:.1f} ms")
    if not det_rows:
        print("WARNING: no deterministic background row; correctness checks are vacuous")

    rng = random.Random(a.seed)

    def delay():
        time.sleep(rng.uniform(0.05, 0.6) * bg_ms / 1000)

    def finish_bg():
        bgk.wait()
        return bgk.outputs()

    def restore():
        """Full task-boundary yield, then resume with every worker (clears releases)."""
        t0 = time.perf_counter()
        yielded, _ = bgk.yield_now()
        if not yielded:
            return False, (time.perf_counter() - t0) * 1000
        bg.resume()
        return True, (time.perf_counter() - t0) * 1000

    results = {"P1": [], "P2": [], "P3": [], "F": []}
    for trial in range(a.trials):
        # P1: release and run to the end with the remaining workers -----------------------
        stage(bgk, bg_rows)
        t0 = time.perf_counter()
        bg.launch()
        delay()
        rel_ms = bgk.mpk.partial_yield(release_ids) * 1000
        out = finish_bg()
        results["P1"].append(dict(release_ms=rel_ms, total_ms=(time.perf_counter() - t0) * 1000,
                                  **check_rows(out, ref, det_rows)))

        # P2: release, hold, restore -------------------------------------------------------
        stage(bgk, bg_rows)
        bg.launch()
        delay()
        rel_ms = bgk.mpk.partial_yield(release_ids) * 1000
        time.sleep(0.05)
        restored, restore_ms = restore()
        out = finish_bg()
        results["P2"].append(dict(release_ms=rel_ms, restored=restored, restore_ms=restore_ms,
                                  **check_rows(out, ref, det_rows)))

        # P3: release, urgent on freed SMs while the background keeps going, restore -------
        stage(bgk, bg_rows)
        bg.launch()
        delay()
        t_arr = time.perf_counter()
        rel_ms = bgk.mpk.partial_yield(release_ids) * 1000
        tok0 = bg.tokens_so_far()
        t1 = time.perf_counter()
        stage(smk, ur_rows)
        reset_ms = (time.perf_counter() - t1) * 1000
        smk.launch()
        smk.wait()
        t_done = time.perf_counter()
        bg_tok_during = bg.tokens_so_far() - tok0
        restored, restore_ms = restore()
        out = finish_bg()
        ur_ok = smk.outputs() == R["urgent_small_ref"]
        results["P3"].append(dict(release_ms=rel_ms, reset_ms=reset_ms,
                                  urgent_latency_ms=(t_done - t_arr) * 1000,
                                  bg_tokens_during_urgent=bg_tok_during,
                                  bg_tok_s_during_urgent=bg_tok_during / (t_done - t_arr - rel_ms / 1000),
                                  restored=restored, restore_ms=restore_ms,
                                  urgent_identical=ur_ok, **check_rows(out, ref, det_rows)))

        # F: full task-boundary yield, full-GPU urgent, resume (the existing path) ----------
        stage(bgk, bg_rows)
        bg.launch()
        delay()
        t_arr = time.perf_counter()
        yielded, y_ms = bgk.yield_now()
        if yielded:
            stage(urk, ur_rows)
            urk.run()
            t_done = time.perf_counter()
            bg.resume()
        else:
            t_done = time.perf_counter()
        out = finish_bg()
        results["F"].append(dict(yielded=yielded, yield_ms=y_ms, urgent_latency_ms=(t_done - t_arr) * 1000,
                                 urgent_identical=urk.outputs() == R["urgent_full_ref"],
                                 **check_rows(out, ref, det_rows)))
        print(f"trial {trial}: P1 rel {results['P1'][-1]['release_ms']:.2f} ms ok={results['P1'][-1]['identical']} | "
              f"P2 ok={results['P2'][-1]['identical']} | "
              f"P3 urgent {results['P3'][-1]['urgent_latency_ms']:.1f} ms, bg {results['P3'][-1]['bg_tok_s_during_urgent']:.0f} tok/s, "
              f"ok={results['P3'][-1]['identical']}/{results['P3'][-1]['urgent_identical']} | "
              f"F urgent {results['F'][-1]['urgent_latency_ms']:.1f} ms ok={results['F'][-1]['identical']}", flush=True)

    R["trials"] = results

    def med(xs):
        xs = [x for x in xs if x is not None]
        return statistics.median(xs) if xs else None

    S = {}
    for p in ("P1", "P2", "P3", "F"):
        S[f"{p}_identical"] = f"{sum(r['identical'] for r in results[p])}/{len(results[p])}"
    for p in ("P1", "P2", "P3"):
        rs = [r["release_ms"] for r in results[p]]
        S[f"{p}_release_ms_median"], S[f"{p}_release_ms_max"] = med(rs), max(rs)
    S["P3_urgent_ms_median"] = med(r["urgent_latency_ms"] for r in results["P3"])
    S["P3_urgent_identical"] = f"{sum(r['urgent_identical'] for r in results['P3'])}/{a.trials}"
    S["P3_reset_ms_median"] = med(r["reset_ms"] for r in results["P3"])
    S["P3_bg_tok_s_during_urgent_median"] = med(r["bg_tok_s_during_urgent"] for r in results["P3"])
    S["P3_restore_ms_median"] = med(r["restore_ms"] for r in results["P3"])
    S["F_urgent_ms_median"] = med(r["urgent_latency_ms"] for r in results["F"] if r["yielded"])
    S["F_urgent_identical"] = f"{sum(r['urgent_identical'] for r in results['F'] if r['yielded'])}/{sum(r['yielded'] for r in results['F'])}"
    S["bg_alone_tok_s"] = R["bg_alone_tok_s"]
    S["urgent_small_alone_ms"] = R["urgent_small_alone_ms"]
    S["urgent_full_alone_ms"] = R["urgent_full_alone_ms"]
    R["summary"] = S
    print("RESULT " + json.dumps(S))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(R, f, indent=1)
    for k in (smk, urk, bgk):
        k.finalize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["compile", "run", "bench"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache_py"))
    p.add_argument("--bg-batch", type=int, default=8)
    p.add_argument("--bg-seq", type=int, default=512)
    p.add_argument("--bg-prompt", type=int, default=32)
    p.add_argument("--urgent-seq", type=int, default=80)
    p.add_argument("--urgent-prompt", type=int, default=24)
    p.add_argument("--urgent-workers", type=int, default=40,
                   help="workers of the small urgent kernel; with its scheduler SMs it must fit "
                        "in the released SMs (40 workers + 5 scheduler SMs <= 48)")
    p.add_argument("--release", type=int, default=48, help="background workers to release (<= 48)")
    # valid urgent worker counts (LM head split): 8 10 12 15 16 20 24 25 30 32 40 48 ...
    p.add_argument("--ref-runs", type=int, default=3)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--bg-only", action="store_true", help="compile: background kernel only")
    a = p.parse_args()
    dict(compile=cmd_compile, run=cmd_run, bench=cmd_bench)[a.cmd](a)


if __name__ == "__main__":
    main()
