#!/usr/bin/env python3
"""A4 on A100: per-task logging across yields/resumes on the Qwen3 MPK decode.

    python profiling/a4_task_log_test.py run <out_stem> --yields N --gap-ms G [--capacity C] \
        -- <run_batch_perf.py> [its args...]

Wraps PersistentKernel.__call__: enables the A4 task logger, launches, then N times
{sleep G ms, request_revocation(), wait(), dump the log chunk, call again = resume}.
Writes <out_stem>.csv (launch_id,task_id), <out_stem>.csv.meta.json (per-chunk counts and
overflow) and <out_stem>.tokens.npy. N=0 is the uninterrupted reference.
Then:  python tools/check_mpk_task_log.py --ref ref.csv run.csv
       python profiling/a4_task_log_test.py compare ref_stem run_stem...   (tokens)
Needs the A4/A5 MPK tree (wait() returns True when stopped by revocation).
"""
import json
import os
import runpy
import sys
import time

import numpy as np


def run(stem, yields, gap_ms, capacity, script, script_args, random_gap):
    import random
    import mirage.mpk.persistent_kernel as pkm
    rng = random.Random(0)
    csv_path = stem + ".csv"
    for p in (csv_path, csv_path + ".meta.json"):
        if os.path.exists(p):
            os.remove(p)
    chunks, events = [], []
    orig_call = pkm.PersistentKernel.__call__

    def dump(self, tag):
        info = self.write_task_log(csv_path)
        info["after"] = tag
        chunks.append(info)

    def call_with_yields(self, **kw):
        self.enable_task_logging(capacity)          # before the first launch
        t0 = time.perf_counter()
        orig_call(self, **kw)
        for i in range(yields):
            time.sleep((gap_ms * (0.5 + rng.random()) if random_gap else gap_ms) / 1e3)
            self.request_revocation()
            revoked = self.wait()
            dump(self, f"yield_{i}")
            events.append({"i": i, "revoked": bool(revoked)})
            if not revoked:                          # kernel finished before the yield
                break
            orig_call(self, **kw)                    # resume
        if not events or events[-1]["revoked"]:
            revoked = self.wait()                    # natural completion
            dump(self, "final")
            events.append({"final_revoked": bool(revoked)})
        events.append({"total_ms": (time.perf_counter() - t0) * 1e3})

    pkm.PersistentKernel.__call__ = call_with_yields
    captured = {}

    def grab(frame, event, _arg):
        if event == "return" and frame.f_code.co_name == "main" and "tokens" in frame.f_locals:
            captured.update({k: frame.f_locals[k] for k in ("tokens", "step")})

    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    sys.argv = [script] + script_args
    sys.setprofile(grab)
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.setprofile(None)
    np.save(stem + ".tokens.npy", captured["tokens"].cpu().numpy())
    meta = {"yields_requested": yields, "capacity": capacity, "chunks": chunks, "events": events,
            "steps": captured["step"].cpu().numpy().tolist()}
    json.dump(meta, open(csv_path + ".meta.json", "w"), indent=1)
    done = sum(1 for e in events if e.get("revoked"))
    print(f"[a4] yields_done={done}/{yields} chunks={[c['total_count'] for c in chunks]} "
          f"overflow={any(c['overflow'] for c in chunks)}")


def compare(ref, stems):
    r = np.load(ref + ".tokens.npy")
    ok = True
    for s in stems:
        t = np.load(s + ".tokens.npy")
        same = t.shape == r.shape and np.array_equal(t, r)
        ok &= same
        print(f"[a4] tokens {os.path.basename(s)} vs {os.path.basename(ref)}: {'IDENTICAL' if same else 'DIFFERENT'}")
    print("[a4] TOKENS", "PASS" if ok else "FAIL")
    return ok


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3:]) else 1)
    if len(sys.argv) < 3 or sys.argv[1] != "run" or "--" not in sys.argv:
        sys.exit(__doc__)
    i = sys.argv.index("--")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--yields", type=int, default=0)
    ap.add_argument("--gap-ms", type=float, default=50)
    ap.add_argument("--capacity", type=int, default=16_000_000, help="log entries (16 B each) per chunk")
    ap.add_argument("--random-gap", action="store_true")
    a = ap.parse_args(sys.argv[2:i])
    run(a.stem, a.yields, a.gap_ms, a.capacity, sys.argv[i + 1], sys.argv[i + 2:], a.random_gap)


if __name__ == "__main__":
    main()
