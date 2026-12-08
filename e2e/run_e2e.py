"""C: end-to-end urgent-request experiment on MPK.

A background MPK kernel decodes batches back to back. Urgent requests arrive from a C3
workload (workload/gen.py) and run on a separate pre-compiled batch-1 MPK kernel
(part_d/common/mpk_runner.py). Policies:

  preempt  yield the background at a task boundary, run the urgent request, resume
           (run with MPK_YIELD_MODE=task)
  drain    same, but the yield drains the queued work first (MPK_YIELD_MODE=drain)
  wait     no preemption: urgent requests wait until the background batch finishes
  kill     (not yet: MPK cannot discard a checkpoint and relaunch fresh; needs a small
           MPK addition that also resets the stopped-scheduler counter)

    python e2e/run_e2e.py compile --cache results/kernel_cache
    python e2e/run_e2e.py run --policy preempt --urgent-rate 1 --duration 30 --out x.json

Urgent requests take their prompt length from the workload and decode to --urgent-seq
tokens in total (MPK ends every request at the kernel's max length).
"""
import argparse
import collections
import json
import os
import random
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "part_d"))
sys.path.insert(0, os.path.join(REPO, "workload"))
import torch  # noqa: E402
import gen  # noqa: E402
from common.mpk_runner import (KernelCfg, MPKKernel, allocate_kv_cache,  # noqa: E402
                               check_patched_mpk, kernel_dir, load_shared)

TEXT = ("Item {i}: the quick brown fox jumps over the lazy dog while the committee reviews "
        "the quarterly report on infrastructure spending. ")


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    return bg, ur


def prompt_ids(tok, n, salt):
    ids = tok("".join(TEXT.format(i=salt * 1000 + i) for i in range(n // 8 + 4))).input_ids
    return ids[:n]


def stage(k, rows):
    """Write token-id prompts into the kernel's rows and reset MPK's request state.
    Needs an idle GPU (MPK's request reset is a small kernel that cannot run next to a
    persistent kernel)."""
    k.tokens.zero_()
    for r, ids in enumerate(rows):
        k.tokens[r, :len(ids)] = torch.tensor(ids, device="cuda")
    k.prompt_lengths.copy_(torch.tensor([len(x) for x in rows], dtype=torch.int32))
    k.step.zero_()
    k.reset_requests()


def gen_tokens(k):
    return sum(len(o) for o in k.outputs())


def cmd_compile(a):
    check_patched_mpk()
    bg, ur = cfgs(a)
    shared = load_shared(a.model, bg)
    for cfg in (bg, ur):
        out = kernel_dir(a.cache, cfg, a.model)
        if os.path.exists(os.path.join(out, "COMPILED_OK")):
            print(f"{cfg.name}: cached in {out}")
            continue
        kv = None if cfg.name == "background" else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv).compile(out)
        print(f"{cfg.name}: compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
        k.finalize()
        open(os.path.join(out, "COMPILED_OK"), "w").write("ok\n")


def urgent_arrivals(a):
    cfg = json.load(open(gen.PRESET_DIR / f"{a.config}.json")) if not a.config.endswith(".json") \
        else json.load(open(a.config))
    cfg["duration_s"] = a.duration
    if a.urgent_rate is not None:
        cfg["classes"]["urgent"]["arrival"] = {"type": "poisson", "rate": a.urgent_rate}
    if a.urgent_rate == 0:
        return cfg, []
    _, reqs = gen.generate(cfg, seed=a.seed)
    hi = a.urgent_seq - 8                     # leave at least 8 tokens to generate
    return cfg, [(r["arrival_s"], max(1, min(r["prompt_len"], hi)), r["id"])
                 for r in reqs if r["cls"] == "urgent"]


def cmd_run(a):
    if not check_patched_mpk():
        sys.exit("needs the patched MPK (mpk/setup_mpk.sh)")
    mode = os.environ.get("MPK_YIELD_MODE", "task")
    want = "drain" if a.policy == "drain" else "task"
    if a.policy == "kill":
        sys.exit("kill: needs an MPK call to discard a checkpoint (not implemented yet)")
    if a.policy in ("preempt", "drain") and mode != want:
        sys.exit(f"policy {a.policy} needs MPK_YIELD_MODE={want} (got {mode})")
    bg_cfg, ur_cfg = cfgs(a)
    shared = load_shared(a.model, bg_cfg)
    bg = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    _, ur_kv = allocate_kv_cache(shared, ur_cfg)
    ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
    tok = shared.tokenizer

    bg_rows = [prompt_ids(tok, a.bg_prompt, r) for r in range(a.bg_batch)]
    per_batch = a.bg_batch * (a.bg_seq - a.bg_prompt)
    wl_cfg, arrivals = urgent_arrivals(a)
    print(f"policy={a.policy} yield_mode={mode} urgent arrivals={len(arrivals)} in {a.duration} s "
          f"(rate {a.urgent_rate}); background batch {a.bg_batch} x {a.bg_seq - a.bg_prompt} tokens",
          flush=True)

    # warm-up and references (GPU idle)
    stage(bg, bg_rows); bg_ms = bg.run(); bg_ref = bg.outputs()
    stage(bg, bg_rows); bg_ms = bg.run()
    ur_alone = {}
    for L in sorted({L for _, L, _ in arrivals})[:3] or [16]:
        stage(ur, [prompt_ids(tok, L, 999)]); ur.run()
        stage(ur, [prompt_ids(tok, L, 999)]); ur_alone[L] = ur.run()
    print(f"background batch alone {bg_ms:.0f} ms; urgent alone {ur_alone}", flush=True)

    S = dict(batches_done=0, batches_ok=0, tokens=0, killed_tokens=0, yields=[], resumes=[])
    urgent = []
    pending = collections.deque()
    nxt = 0
    ev = None                                  # CUDA event marking background completion

    def bg_start():
        nonlocal ev
        stage(bg, bg_rows)
        bg.launch()
        ev = torch.cuda.Event(); ev.record()

    def bg_finished():
        """Count a background batch that ran to completion."""
        nonlocal ev
        S["batches_done"] += 1
        S["tokens"] += per_batch
        S["batches_ok"] += int(bg.outputs() == bg_ref)
        ev = None

    def serve(t0):
        """Run every pending urgent request back to back (GPU must be free)."""
        nonlocal nxt
        while True:
            now = time.perf_counter() - t0
            while nxt < len(arrivals) and arrivals[nxt][0] <= now:
                pending.append(arrivals[nxt]); nxt += 1
            if not pending:
                return
            t_arr, L, rid = pending.popleft()
            stage(ur, [prompt_ids(tok, L, rid)])
            t_s = time.perf_counter() - t0
            ur.run()
            t_e = time.perf_counter() - t0
            urgent.append(dict(id=rid, prompt_len=L, arrival_s=t_arr, start_s=t_s, done_s=t_e,
                               wait_ms=(t_s - t_arr) * 1e3, latency_ms=(t_e - t_arr) * 1e3,
                               service_ms=(t_e - t_s) * 1e3, tokens=len(ur.outputs()[0])))

    def stop_bg():
        """Yield the running background. Returns True if it was stopped (checkpoint kept),
        False if it had already finished."""
        yielded, ms = bg.yield_now()
        if yielded:
            S["yields"].append(ms)
            return True
        bg_finished()
        return False

    t0 = time.perf_counter()
    bg_start()
    while True:
        now = time.perf_counter() - t0
        running = ev is not None
        if running and ev.query():             # background batch finished on its own
            bg.wait(); bg_finished(); running = False
        due = nxt < len(arrivals) and arrivals[nxt][0] <= now
        if now >= a.duration:
            break
        if due and (not running or a.policy != "wait"):
            if running:
                stopped = stop_bg()
                if stopped and a.policy == "kill":
                    S["killed_tokens"] += gen_tokens(bg)
            else:
                stopped = False
            serve(t0)
            if stopped and a.policy in ("preempt", "drain"):
                t_r = time.perf_counter()
                bg.resume()
                ev = torch.cuda.Event(); ev.record()
                S["resumes"].append((time.perf_counter() - t_r) * 1e3)
            else:
                bg_start()                     # kill: restart from scratch; else next batch
            continue
        if not running:
            if a.policy == "wait":
                serve(t0)
            bg_start()
            continue
        time.sleep(a.poll_us / 1e6)

    # End: requests that already arrived are still served under the same policy.
    if ev is not None:
        if a.policy == "wait" and (pending or (nxt < len(arrivals) and arrivals[nxt][0] < a.duration)):
            bg.wait(); bg_finished()
        else:
            if stop_bg():
                S["tokens"] += gen_tokens(bg)  # partial progress of the interrupted batch
    serve(t0)
    t_end = time.perf_counter() - t0
    arrived = [x for x in arrivals if x[0] < a.duration]
    served = [u for u in urgent if u["arrival_s"] < a.duration]

    lat = sorted(u["latency_ms"] for u in served)
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None  # noqa: E731
    R = dict(policy=a.policy, yield_mode=mode, model=a.model, urgent_rate=a.urgent_rate,
             duration_s=a.duration, elapsed_s=t_end, config=a.config, seed=a.seed,
             bg=dict(batch=a.bg_batch, seq=a.bg_seq, prompt=a.bg_prompt, alone_ms=bg_ms,
                     batches_done=S["batches_done"], batches_identical=S["batches_ok"],
                     tokens=S["tokens"], killed_tokens=S["killed_tokens"],
                     tokens_per_s=S["tokens"] / t_end),
             urgent=dict(arrived=len(arrived), served=len(served), alone_ms=ur_alone,
                         latency_ms_mean=statistics.mean(lat) if lat else None,
                         latency_ms_p50=pct(0.5), latency_ms_p90=pct(0.9), latency_ms_p99=pct(0.99),
                         latency_ms_max=lat[-1] if lat else None,
                         wait_ms_mean=statistics.mean(u["wait_ms"] for u in served) if served else None),
             yields=dict(n=len(S["yields"]), mean_ms=statistics.mean(S["yields"]) if S["yields"] else None,
                         max_ms=max(S["yields"]) if S["yields"] else None),
             resume_ms_mean=statistics.mean(S["resumes"]) if S["resumes"] else None,
             requests=urgent, workload=wl_cfg)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1)
    u = R["urgent"]
    print(f"RESULT policy={a.policy} rate={a.urgent_rate}: urgent {u['served']}/{u['arrived']} "
          f"latency p50 {u['latency_ms_p50'] or 0:.1f} p99 {u['latency_ms_p99'] or 0:.1f} "
          f"max {u['latency_ms_max'] or 0:.1f} ms | background {R['bg']['tokens_per_s']:.0f} tok/s "
          f"({S['batches_ok']}/{S['batches_done']} batches identical, {S['killed_tokens']} tokens killed) "
          f"| yields {len(S['yields'])}", flush=True)
    ur.finalize(); bg.finalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "run"])
    ap.add_argument("--policy", choices=["preempt", "drain", "wait", "kill"], default="preempt")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache"))
    ap.add_argument("--config", default="poisson", help="C3 preset name or config path")
    ap.add_argument("--urgent-rate", type=float, default=None, help="override: Poisson urgent rate (/s)")
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-seq", type=int, default=512)
    ap.add_argument("--bg-prompt", type=int, default=32)
    ap.add_argument("--urgent-seq", type=int, default=80)
    ap.add_argument("--poll-us", type=float, default=100)
    ap.add_argument("--out", default="results/e2e/run.json")
    a = ap.parse_args()
    {"compile": cmd_compile, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
