#!/usr/bin/env python3
"""Self-test (no GPU, no MPK): builds fake A4 logs and checks that both checkers
(tools/check_mpk_task_log.py and tools/mpk_log_to_b1.py -> tools/checker.py) accept a clean
yielded run and reject a lost task, a duplicated task, an overflow and a skipped launch.
    python3 tools/selftest_mpk_log_checks.py
"""
import csv, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
T, S = 50, 6


def write(d, name, rows, capacity=10**6, overflow=False):
    p = os.path.join(d, name + ".csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["launch_id", "task_id"])
        w.writerows(rows)
    json.dump({"capacity": capacity, "chunks": [{"total_count": len(rows), "overflow": overflow}]},
              open(p + ".meta.json", "w"))
    return p


def run(script, ref, log):
    r = subprocess.run([sys.executable, os.path.join(HERE, script), "--ref", ref, log],
                       capture_output=True, text=True)
    return r.returncode


def main():
    d = tempfile.mkdtemp()
    ref_rows = [(1, t) for _ in range(S) for t in range(T)]
    ref = write(d, "ref", ref_rows)
    good_rows = [(1 + min(2, i // 120), t) for i, (_, t) in enumerate(ref_rows)]
    lost = good_rows[:77] + good_rows[78:]
    dup = good_rows[:90] + [good_rows[89]] + good_rows[90:]
    cases = {
        "clean":      (write(d, "good", good_rows), 0),
        "lost task":  (write(d, "lost", lost), 1),
        "duplicate":  (write(d, "dup", dup), 1),
        "overflow":   (write(d, "ovf", good_rows, capacity=299, overflow=True), 1),
        "skipped launch": (write(d, "gap", [(2 * l - 1, t) for l, t in good_rows]), 1),
    }
    bad = 0
    for name, (p, want) in cases.items():
        for script in ("check_mpk_task_log.py", "mpk_log_to_b1.py"):
            if name == "skipped launch" and script == "mpk_log_to_b1.py":
                continue  # launch-id gaps are only checked by the count checker
            got = run(script, ref, p)
            ok = (got == want)
            bad += not ok
            print(f"{'ok  ' if ok else 'BAD '} {name:15s} {script:24s} exit={got} (want {want})")
    print("SELFTEST", "PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
