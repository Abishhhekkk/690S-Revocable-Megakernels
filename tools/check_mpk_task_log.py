#!/usr/bin/env python3
"""A4 exactly-once check on MPK per-task logs (launch_id, task_id CSV rows).

    python3 tools/check_mpk_task_log.py --ref ref_task_log.csv  yielded_task_log.csv [--overflow-ok]

The MPK logger records one row per COMPLETED worker task: (launch_id, task_id).
No step number or timestamp is recorded, so this checks COUNTS:

  1. no log overflow   (the harness writes <csv>.meta.json with overflow flags)
  2. same multiset     every task_id runs exactly as many times in the yielded run
                       (all launches together) as in an uninterrupted reference run
                       of the same workload -> nothing lost, nothing run twice
  3. uniform counts    in the reference every task_id runs the same number of times
                       (= decode steps); the yielded run must show the same
  4. launches          launch ids are 1..n without gaps (every resume was logged)

Limit: a lost task and a duplicate of the SAME task_id in a different step cancel out
in a count. Adding the step/iteration to the log record closes that gap.
Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter


def load(path):
    rows = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        for row in r:
            if not row or row[0] == "launch_id":     # header (also repeated on append)
                continue
            rows.append((int(row[0]), int(row[1])))
    return rows


def meta_overflow(path):
    m = path + ".meta.json"
    if not os.path.exists(m):
        return None
    return any(c.get("overflow") for c in json.load(open(m)).get("chunks", []))


def check(ref_rows, rows, ref_overflow, overflow):
    errs, info = [], []
    ref = Counter(t for _, t in ref_rows)
    got = Counter(t for _, t in rows)
    if ref_overflow or overflow:
        errs.append(("overflow", f"log overflowed (ref={ref_overflow}, run={overflow}); counts are incomplete"))
    if overflow is None or ref_overflow is None:
        info.append("no .meta.json next to a log: overflow could not be checked")
    ref_counts = Counter(ref.values())
    if len(ref_counts) != 1:
        errs.append(("reference", f"reference counts not uniform: {dict(sorted(ref_counts.items()))} "
                                  "(different task ids ran different numbers of times)"))
    steps = max(ref_counts) if ref_counts else 0
    lost = {t: ref[t] - got.get(t, 0) for t in ref if got.get(t, 0) < ref[t]}
    dup = {t: got[t] - ref.get(t, 0) for t in got if got[t] > ref.get(t, 0)}
    for t, n in sorted(lost.items())[:10]:
        errs.append(("lost", f"task {t}: ran {got.get(t, 0)}x, reference {ref[t]}x ({n} missing)"))
    for t, n in sorted(dup.items())[:10]:
        errs.append(("duplicate", f"task {t}: ran {got[t]}x, reference {ref.get(t, 0)}x ({n} extra)"))
    if len(lost) > 10:
        errs.append(("lost", f"... {len(lost)} task ids lost in total"))
    if len(dup) > 10:
        errs.append(("duplicate", f"... {len(dup)} task ids duplicated in total"))
    launches = sorted({l for l, _ in rows})
    if launches != list(range(launches[0], launches[0] + len(launches))) if launches else True:
        errs.append(("launches", f"launch ids not contiguous: {launches}"))
    per_launch = Counter(l for l, _ in rows)
    info.append(f"tasks logged: run={len(rows)} ref={len(ref_rows)}; distinct task ids: {len(got)} vs {len(ref)}; "
                f"steps per task (ref): {steps}")
    info.append("tasks per launch: " + ", ".join(f"{l}:{per_launch[l]}" for l in launches))
    return errs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="CSV of an uninterrupted run of the same workload")
    ap.add_argument("log", nargs="+", help="CSV(s) of yielded runs")
    ap.add_argument("--overflow-ok", action="store_true", help="do not fail when meta is missing")
    a = ap.parse_args()
    ref_rows = load(a.ref)
    ref_ov = meta_overflow(a.ref)
    ok = True
    for p in a.log:
        errs, info = check(ref_rows, load(p), ref_ov, meta_overflow(p))
        print(f"== {p}")
        for i in info:
            print("   " + i)
        for c, m in errs:
            print(f"   FAIL [{c}] {m}")
        print(f"   {'PASS' if not errs else 'FAIL'}")
        ok &= not errs
    print("A4 CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
