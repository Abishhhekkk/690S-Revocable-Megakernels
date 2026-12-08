"""C baselines against yielding, one A100, Qwen3-1.7B (kernels shared with partial_yield.py).

  prio   Priority stream: the background megakernel runs (96 workers, all SMs); the urgent
         kernel is launched on a high-priority CUDA stream next to it, no yield. Expect it
         to get (almost) no SMs until the background finishes.
  split  Static split (MIG/MPS-style): the background is built with 48 workers and the
         urgent kernel with 40, and both always run side by side. Measures the
         background's throughput with half the GPU and the urgent latency next to it.

    python e2e/baselines.py compile --cache results/kernel_cache_py2
    python e2e/baselines.py prio  --cache results/kernel_cache_py2 --out prio.json
    python e2e/baselines.py split --cache results/kernel_cache_py2 --out split.json

Urgent prompts are staged (request reset) before the background starts, so only the
launch happens at the arrival time.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partial_yield import (REPO, Bg, KernelCfg, MPKKernel, allocate_kv_cache,  # noqa: E402
                           check_patched_mpk, kernel_dir, load_shared, prompt_ids, stage)
import torch  # noqa: E402


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    w = a.split_bg_workers
    bg_half = KernelCfg(f"background_w{w}", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8),
                        max_seq=a.bg_seq, num_workers=w, num_schedulers=4 * -(-w // 8))
    u = a.urgent_workers
    ur_small = KernelCfg(f"urgent_w{u}", batch=1, batch_tokens=8, max_seq=a.urgent_seq,
                         num_workers=u, num_schedulers=4 * -(-u // 8))
    return bg, ur, bg_half, ur_small


def cmd_compile(a):
    check_patched_mpk()
    allc = cfgs(a)
    shared = load_shared(a.model, allc[0])
    for cfg in allc:
        out = kernel_dir(a.cache, cfg, a.model)
        if os.path.exists(os.path.join(out, "COMPILED_OK")):
            print(f"{cfg.name}: cached in {out}")
            continue
        kv = None if cfg.name.startswith("background") else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv).compile(out)
        print(f"{cfg.name}: compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
        k.finalize()
        open(os.path.join(out, "COMPILED_OK"), "w").close()


class Ur:
    """Urgent kernel launched on its own stream; completion seen through an event."""

    def __init__(self, k, priority):
        self.k, self.s, self.ev = k, torch.cuda.Stream(priority=priority), None

    def launch(self):
        with torch.cuda.stream(self.s):
            self.k.launch()
            self.ev = torch.cuda.Event()
            self.ev.record(self.s)


def side_by_side(a, bgk, urk, priority, name):
    """Reference runs alone, then trials with the urgent kernel launched into a running
    background. Returns the result dict."""
    tok = bgk.shared.tokenizer
    bg_rows = [prompt_ids(tok, a.bg_prompt, 100 + r) for r in range(bgk.cfg.batch)]
    ur_rows = [prompt_ids(tok, a.urgent_prompt, 7)]
    bg, ur = Bg(bgk), Ur(urk, priority)
    R = dict(args=vars(a), mode=name, bg_workers=bgk.num_workers, urgent_workers=urk.num_workers,
             urgent_stream_priority=priority)

    def bg_alone():
        stage(bgk, bg_rows)
        t0 = time.perf_counter()
        bg.launch()
        bgk.wait()
        return (time.perf_counter() - t0) * 1000, bgk.outputs()

    def ur_alone():
        stage(urk, ur_rows)
        t0 = time.perf_counter()
        ur.launch()
        urk.wait()
        return (time.perf_counter() - t0) * 1000, urk.outputs()

    bg_alone(), ur_alone()                                          # warm-up
    bg.tokens_so_far()
    bgr = [bg_alone() for _ in range(a.ref_runs)]
    urr = [ur_alone() for _ in range(3)]
    bg_ref, ur_ref = bgr[0][1], urr[0][1]
    det_rows = [r for r in range(bgk.cfg.batch) if all(o[r] == bg_ref[r] for _, o in bgr)]
    bg_ms = statistics.median(t for t, _ in bgr)
    R.update(bg_alone_ms=bg_ms, bg_alone_tok_s=sum(len(o) for o in bg_ref) / bg_ms * 1000,
             urgent_alone_ms=statistics.median(t for t, _ in urr), det_rows=det_rows)
    print(f"[{name}] background alone ({bgk.num_workers} workers): {bg_ms:.0f} ms, "
          f"{R['bg_alone_tok_s']:.0f} tok/s | urgent alone ({urk.num_workers} workers): "
          f"{R['urgent_alone_ms']:.1f} ms", flush=True)

    rng = random.Random(a.seed)
    trials = []
    for t in range(a.trials):
        stage(urk, ur_rows)                     # request reset needs an idle GPU
        stage(bgk, bg_rows)
        t_launch = time.perf_counter()
        bg.launch()
        time.sleep(rng.uniform(0.05, 0.6) * bg_ms / 1000)
        t_arr = time.perf_counter()
        tok0 = bg.tokens_so_far()
        ur.launch()
        t_bg = t_ur = None
        while t_bg is None or t_ur is None:
            now = time.perf_counter()
            if t_ur is None and ur.ev.query():
                t_ur, tok1 = now, bg.tokens_so_far()
            if t_bg is None and bg.ev.query():
                t_bg = now
            time.sleep(20e-6)
        bgk.wait()
        urk.wait()
        out = bgk.outputs()
        lat = (t_ur - t_arr) * 1000
        rec = dict(arrival_ms=(t_arr - t_launch) * 1000, urgent_latency_ms=lat,
                   urgent_done_after_bg=t_ur >= t_bg, bg_remaining_ms=(t_bg - t_arr) * 1000,
                   bg_tok_s_during_urgent=(tok1 - tok0) / max(t_ur - t_arr, 1e-9),
                   urgent_identical=urk.outputs() == ur_ref,
                   bg_identical=all(out[r] == bg_ref[r] for r in det_rows))
        trials.append(rec)
        print(f"[{name}] trial {t}: urgent {lat:.1f} ms (bg had {rec['bg_remaining_ms']:.0f} ms left, "
              f"urgent finished {'after' if rec['urgent_done_after_bg'] else 'before'} bg) "
              f"bg {rec['bg_tok_s_during_urgent']:.0f} tok/s ok={rec['bg_identical']}/{rec['urgent_identical']}",
              flush=True)
    R["trials"] = trials
    lats = [r["urgent_latency_ms"] for r in trials]
    R["summary"] = dict(
        mode=name, bg_alone_tok_s=R["bg_alone_tok_s"], urgent_alone_ms=R["urgent_alone_ms"],
        urgent_ms_median=statistics.median(lats), urgent_ms_max=max(lats),
        urgent_after_bg=f"{sum(r['urgent_done_after_bg'] for r in trials)}/{len(trials)}",
        bg_tok_s_during_urgent_median=statistics.median(r["bg_tok_s_during_urgent"] for r in trials),
        bg_identical=f"{sum(r['bg_identical'] for r in trials)}/{len(trials)}",
        urgent_identical=f"{sum(r['urgent_identical'] for r in trials)}/{len(trials)}")
    print("RESULT " + json.dumps(R["summary"]), flush=True)
    return R


def cmd_side(a, split):
    check_patched_mpk()
    bg_cfg, ur_cfg, half_cfg, small_cfg = cfgs(a)
    b, u = (half_cfg, small_cfg) if split else (bg_cfg, ur_cfg)
    shared = load_shared(a.model, bg_cfg)       # KV sized for the batch; same for both bg kernels
    bgk = MPKKernel(shared, b).load(kernel_dir(a.cache, b, a.model))
    urk = MPKKernel(shared, u, allocate_kv_cache(shared, u)[1]).load(kernel_dir(a.cache, u, a.model))
    R = side_by_side(a, bgk, urk, priority=-1 if not split else 0, name="split" if split else "prio")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(R, f, indent=1)
    urk.finalize()
    bgk.finalize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["compile", "prio", "split"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache_py2"))
    p.add_argument("--bg-batch", type=int, default=8)
    p.add_argument("--bg-seq", type=int, default=512)
    p.add_argument("--bg-prompt", type=int, default=32)
    p.add_argument("--urgent-seq", type=int, default=80)
    p.add_argument("--urgent-prompt", type=int, default=24)
    p.add_argument("--split-bg-workers", type=int, default=48,
                   help="48 workers + 6 scheduler SMs, leaving room for the urgent kernel")
    p.add_argument("--urgent-workers", type=int, default=40)
    p.add_argument("--ref-runs", type=int, default=3)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()
    if a.cmd == "compile":
        cmd_compile(a)
    else:
        cmd_side(a, split=a.cmd == "split")


if __name__ == "__main__":
    main()
