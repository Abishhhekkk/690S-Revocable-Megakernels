#!/usr/bin/env python3
"""Convert Abhishek's MPK A4 task log (launch_id,task_id CSV) to the B1 checker's inputs
and run tools/checker.py on it.

    python3 tools/mpk_log_to_b1.py --ref ref.csv run.csv [--out DIR]

* task graph: the task ids seen in the uninterrupted reference run; num_steps = how many
  times each id ran there (must be uniform). No edges (see below).
* records: one per CSV row, step = k-th occurrence of that task_id in file order
  (chunks are in launch order), launch_id as logged, unique worker id per record.
* B1 checks that therefore apply: exactly-once per (step, task_id) across ALL launches,
  unknown ids / steps, overflow. missing_task = lost, duplicate_task/unknown step = run twice.
* NOT checked: dependency order, cross-step order, worker overlap. The MPK log has no
  timestamps, so start/end are just log order and carry no information. Those checks need
  the task graph edges + start/end/worker/step in the MPK record.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checker  # noqa: E402
from check_mpk_task_log import load, meta_overflow  # noqa: E402


def meta_counts(path):
    m = path + ".meta.json"
    if not os.path.exists(m):
        return None
    chunks = json.load(open(m)).get("chunks", [])
    return sum(c["total_count"] for c in chunks)


def convert(rows, out_bin):
    seen = defaultdict(int)
    rec = np.zeros(len(rows), dtype=checker.TASK_RECORD_DTYPE)
    for i, (launch, tid) in enumerate(rows):
        rec[i]["task_id"] = tid
        rec[i]["step"] = seen[tid]
        seen[tid] += 1
        rec[i]["launch_id"] = launch
        rec[i]["start_ns"] = i + 1       # log order only; no timing information
        rec[i]["end_ns"] = i + 1
        rec[i]["worker_id"] = i          # unique: worker-overlap check is vacuous
    rec.tofile(out_bin)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("log", nargs="+")
    ap.add_argument("--out", default=None, help="keep task_log.bin/task_graph.json here")
    a = ap.parse_args()
    ref_rows = load(a.ref)
    ref = Counter(t for _, t in ref_rows)
    counts = set(ref.values())
    if len(counts) != 1:
        sys.exit(f"reference run not uniform (ids ran {sorted(counts)} times); cannot build graph")
    steps = counts.pop()
    graph = {"num_steps": steps, "cross_step": "none",
             "tasks": [{"id": t, "deps": []} for t in sorted(ref)]}
    ok = True
    for p in a.log:
        rows = load(p)
        out = a.out or os.path.dirname(os.path.abspath(p))
        os.makedirs(out, exist_ok=True)
        stem = os.path.join(out, os.path.basename(p).rsplit(".", 1)[0])
        g = dict(graph)
        n = meta_counts(p)
        if n is not None:
            cap = json.load(open(p + ".meta.json")).get("capacity", 1 << 62)
            g["log_count"], g["log_capacity"] = n, cap
        rec = convert(rows, stem + ".task_log.bin")
        json.dump(g, open(stem + ".task_graph.json", "w"))
        rep = checker.check(rec, g)
        print(f"== {p}  ({len(rows)} rows, {steps} steps, {len(graph['tasks'])} tasks/step)")
        rep.print()
        ok &= rep.ok
    print("B1 CHECK ON MPK LOGS", "PASS" if ok else "FAIL")
    print("(dependency / cross-step / worker-overlap checks are vacuous here: no timestamps in the MPK log)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
