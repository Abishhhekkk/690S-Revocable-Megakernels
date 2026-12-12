#!/usr/bin/env python3
"""B5 on A100: release worker SMs of a running MPK kernel, run other work on them,
bring the workers back, and check the model output is unchanged.

    python profiling/b5_release_test.py run <out_stem> --cycles N --k K --gap-ms G \
        --pause-ms P [--urgent] [--random-gap] -- <run_batch_perf.py> [its args...]
    python profiling/b5_release_test.py compare <ref_stem> <stem> [<stem> ...]

`run` executes MPK's run_batch_perf.py. After MPK launches it waits G ms, then N times:
  release_workers(K)  -> wait until those workers are RELEASED (latency recorded)
  hold for P ms; with --urgent a torch matmul burst runs on its own stream meanwhile
  rejoin_workers(ids)
It saves <out_stem>.tokens.npy and <out_stem>.json. N=0 is the uninterrupted reference.
The kernel is NOT stopped: the remaining workers and all schedulers keep running.

`compare` checks every run's tokens are bit-identical to the reference.
"""
import json
import os
import runpy
import sys
import time

import numpy as np

STOPPED = 3
RELEASED = 4


def urgent_burst(duration_s, n=4096, max_iters=100):
    """Run matmuls on a separate stream for duration_s; return (iterations, seconds)."""
    import torch
    s = torch.cuda.Stream()
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    with torch.cuda.stream(s):
        a @ b                                   # warm up (cuBLAS init)
    s.synchronize()
    it = 0
    t0 = time.perf_counter()
    with torch.cuda.stream(s):
        while time.perf_counter() - t0 < duration_s and it < max_iters:
            a @ b
            it += 1
    s.synchronize()
    return it, time.perf_counter() - t0


def run(stem, cycles, k, gap_ms, pause_ms, urgent, script, script_args, random_gap=False, timeout_s=5.0):
    import random
    import mirage.mpk.persistent_kernel as pkm
    rng = random.Random(0)
    events = []
    orig_call = pkm.PersistentKernel.__call__

    def call_with_release(self, **kw):
        if urgent:
            urgent_burst(0.05)                 # warm up torch/cuBLAS BEFORE the kernel runs: its
                                               # first call took ~3.4 s while workers were out
        t0 = time.perf_counter()
        orig_call(self, **kw)
        for i in range(cycles):
            time.sleep((gap_ms * (0.5 + rng.random()) if random_gap else gap_ms) / 1e3)
            ev = {"i": i, "t_since_launch_ms": (time.perf_counter() - t0) * 1e3}
            try:
                a = time.perf_counter()
                ids = self.release_workers(k)
            except Exception as e:             # kernel already finished
                ev["error"] = f"request: {e}"
                events.append(ev)
                break
            ev["requested_ids"] = ids
            finished = False
            while True:                        # poll until released (or kernel ended)
                st = self.worker_states()
                if all(st[w] == RELEASED for w in ids):
                    break
                if any(st[w] == STOPPED for w in ids):
                    finished = True
                    break
                if time.perf_counter() - a > timeout_s:
                    ev["error"] = "timeout waiting for release"
                    ev["states_at_timeout"] = self.worker_states()
                    break
                time.sleep(0.0005)
            if finished or "error" in ev:
                ev.setdefault("error", "kernel finished before release completed")
                events.append(ev)
                break
            ev["release_ms"] = (time.perf_counter() - a) * 1e3
            ev["released_count"] = sum(1 for w in self.worker_states() if w == RELEASED)
            if urgent:
                it, secs = urgent_burst(pause_ms / 1e3)
                ev["urgent_matmuls"] = it
                ev["urgent_s"] = secs
                ev["ms_per_matmul"] = secs * 1e3 / max(it, 1)
            else:
                time.sleep(pause_ms / 1e3)
            c = time.perf_counter()
            self.rejoin_workers(ids)
            ev["rejoin_call_ms"] = (time.perf_counter() - c) * 1e3
            events.append(ev)
        self.wait()                            # natural completion (all workers incl. rejoined)
        events.append({"done_ms": (time.perf_counter() - t0) * 1e3})
        if os.environ.get("MPK_TASK_TRACE"):   # per-task records (patch 0006) for tools/mpk_trace_to_b1.py
            try:
                rec, count, cap = self.task_trace()
                np.save(stem + ".trace.npy", rec)
                with open(stem + ".trace.json", "w") as tf:
                    json.dump({"count": count, "capacity": cap}, tf)
            except Exception as e:
                events.append({"trace_error": str(e)})

    pkm.PersistentKernel.__call__ = call_with_release

    captured = {}

    def grab(frame, event, _arg):
        if event == "return" and frame.f_code.co_name == "main" and "tokens" in frame.f_locals:
            captured.update({kk: frame.f_locals[kk] for kk in ("tokens", "step")})

    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    sys.argv = [script] + script_args
    sys.setprofile(grab)
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.setprofile(None)

    tokens = captured["tokens"].cpu().numpy()
    steps = captured["step"].cpu().numpy()
    np.save(stem + ".tokens.npy", tokens)
    ok = [e for e in events if "release_ms" in e]
    summary = {"cycles_requested": cycles, "cycles_done": len(ok), "k": k,
               "gap_ms": gap_ms, "pause_ms": pause_ms, "urgent": urgent,
               "steps": steps.tolist(), "events": events}
    if ok:
        rl = sorted(e["release_ms"] for e in ok)
        summary.update(release_ms_p50=rl[len(rl) // 2], release_ms_max=rl[-1],
                       release_ms_mean=sum(rl) / len(rl),
                       release_ms_p90=rl[min(len(rl) - 1, int(0.9 * len(rl)))],
                       released_ok=all(e["released_count"] >= len(e["requested_ids"]) for e in ok))
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print("[b5] " + json.dumps({kk: v for kk, v in summary.items() if kk != "events"}))
    for e in events:
        print("[b5]   " + json.dumps(e))


def compare(ref, stems):
    r = np.load(ref + ".tokens.npy")
    rsteps = json.load(open(ref + ".json"))["steps"]
    ok = True
    for s in stems:
        t = np.load(s + ".tokens.npy")
        j = json.load(open(s + ".json"))
        same = t.shape == r.shape and np.array_equal(t, r) and j["steps"] == rsteps
        ok &= same
        detail = ""
        if not same and t.shape == r.shape:
            diff = np.argwhere(t != r)
            if len(diff):
                req, pos = diff[0]
                detail = f" first mismatch: request {req} position {pos}, {int((t != r).sum())} tokens differ"
        done = j.get("cycles_done", 0)
        print(f"[b5] {os.path.basename(s)} vs {os.path.basename(ref)}: "
              f"{'IDENTICAL' if same else 'DIFFERENT'}{detail} (release cycles completed: {done})")
    print(f"[b5] COMPARE {'PASS' if ok else 'FAIL'}")
    return ok


def membership(bases, runs):
    """Is each run's token output equal to the output of SOME uninterrupted baseline run?
    Needed when the baseline itself is not bit-reproducible (observed for R=8)."""
    B = [np.load(b + ".tokens.npy") for b in bases]
    groups = []                                   # distinct baseline outputs and who produced them
    for b, t in zip(bases, B):
        for g in groups:
            if g[0].shape == t.shape and np.array_equal(g[0], t):
                g[1].append(os.path.basename(b))
                break
        else:
            groups.append((t, [os.path.basename(b)]))
    print(f"[b5] {len(bases)} baseline runs give {len(groups)} distinct output(s): "
          + "; ".join(",".join(g[1]) for g in groups))
    ok = True
    for r in runs:
        t = np.load(r + ".tokens.npy")
        match = [i for i, g in enumerate(groups) if g[0].shape == t.shape and np.array_equal(g[0], t)]
        ok &= bool(match)
        print(f"[b5] {os.path.basename(r)}: " + (f"matches baseline output #{match[0]} ({','.join(groups[match[0]][1])})"
              if match else "matches NO baseline output"))
    print("[b5] MEMBERSHIP", "PASS" if ok else "FAIL")
    return ok


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "membership":
        i = sys.argv.index("--")
        sys.exit(0 if membership(sys.argv[2:i], sys.argv[i + 1:]) else 1)
    if sys.argv[1] == "compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3:]) else 1)
    if sys.argv[1] != "run" or "--" not in sys.argv:
        sys.exit(__doc__)
    i = sys.argv.index("--")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--cycles", type=int, default=0)
    ap.add_argument("--k", type=int, default=8, help="workers to release per cycle")
    ap.add_argument("--gap-ms", type=float, default=250)
    ap.add_argument("--pause-ms", type=float, default=20)
    ap.add_argument("--urgent", action="store_true", help="run a matmul burst on the freed SMs")
    ap.add_argument("--random-gap", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=5.0, help="give up waiting for a release after this")
    a = ap.parse_args(sys.argv[2:i])
    run(a.stem, a.cycles, a.k, a.gap_ms, a.pause_ms, a.urgent, sys.argv[i + 1],
        sys.argv[i + 2:], a.random_gap, a.timeout_s)


if __name__ == "__main__":
    main()
