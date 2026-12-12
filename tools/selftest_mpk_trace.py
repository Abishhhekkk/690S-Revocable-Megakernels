#!/usr/bin/env python3
"""Self-test for mpk_trace_to_b1.py on synthetic traces: a clean run must pass and each
injected fault must be caught by the B1 checker under the right category."""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT = np.dtype([("start_ns", "<u8"), ("end_ns", "<u8"), ("task_pos", "<u4"), ("iter", "<u4"),
               ("launch", "<u4"), ("sm", "<u4"), ("worker", "<u4"), ("task_type", "<u4"),
               ("dep_event", "<u8"), ("trig_event", "<u8")])
INV = 0x7ffffffffffffffe


def clean(steps=4):
    rows, t = [], 1000
    for it in range(1, steps + 1):
        # A(0) -> B(1),C(2) in parallel -> D(3)
        spec = [(0, INV, 10, 0, 0), (1, 10, 11, 1, 1), (2, 10, 11, 2, 2), (3, 11, 12, 3, 0)]
        starts = {0: t, 1: t + 100, 2: t + 100, 3: t + 300}
        for pos, dep, trig, w, _ in spec:
            rows.append((starts[pos], starts[pos] + 100, pos, it, 0, w, w, 1, dep, trig))
        t += 1000
    return np.array(rows, dtype=DT)


def run(tmp, name, rec):
    p = os.path.join(tmp, name + ".trace.npy")
    np.save(p, rec)
    return p


def check(ref, run_path):
    r = subprocess.run([sys.executable, os.path.join(HERE, "mpk_trace_to_b1.py"), "--ref", ref, run_path],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        ref = run(tmp, "ref", clean())

        def expect(name, rec, want):
            nonlocal ok
            rc, out = check(ref, run(tmp, name, rec))
            good = (rc == 0) if want is None else (rc == 1 and want in out)
            print(f"{'ok ' if good else 'BAD'} {name:22s} expect {want or 'PASS'}")
            if not good:
                print(out)
            ok &= good

        expect("clean", clean(), None)
        r = clean(); expect("lost_task", np.delete(r, 5), "missing_task")
        r = clean(); expect("run_twice", np.concatenate([r, r[5:6]]), "duplicate_task")
        r = clean(); r[5]["start_ns"] -= 150; expect("started_early", r, "dependency_violation")
        r = clean(); r[4:5]["worker"] = 3; r[8]["worker"] = 3; r[8]["start_ns"] = r[4]["start_ns"] + 10
        r[8]["end_ns"] = r[8]["start_ns"] + 100; expect("worker_overlap", r, "worker_overlap")
        r = clean(); r[:]["launch"] = 0; r[10]["launch"] = 2; expect("other_launch_ok", r, None)
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
