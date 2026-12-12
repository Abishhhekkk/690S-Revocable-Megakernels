#!/usr/bin/env python3
"""Run the (unmodified) B1 checker on MPK per-task traces written by patch 0006.

    python3 tools/mpk_trace_to_b1.py --ref base.trace.npy run1.trace.npy [run2.trace.npy ...]

Each trace row is one executed task: start/end (%globaltimer), task position, iteration
(= decode step), launch (0 main, >0 rejoin/resume), SM, logical worker id, and the two
events the task waits on / triggers.

* graph: taken from the uninterrupted reference run. task id = task position, step =
  iteration - first iteration, deps of a task = all tasks that trigger the event it waits on
  (this is exactly what the worker waits for before starting). cross_step = none.
* The reference is checked first against its own graph (sanity of the extraction).
* B1 checks that apply: exactly-once per (step, task) across all launches (lost / run
  twice), dependency order with real timestamps, one worker slot never running two
  tasks at once (a rejoined worker must not overlap the original), log overflow.
--window A B limits the slow pure-python B1 pass to a range of steps (the exactly-once check is
vectorised and always covers the whole run). Exit code 0 = every run PASS.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checker  # noqa: E402

EVENT_INVALID_ID = 0x7ffffffffffffffe


def load(path):
    rec = np.load(path)
    meta = path.rsplit(".npy", 1)[0] + ".json"
    info = json.load(open(meta)) if os.path.exists(meta) else None
    return rec, info


def build_graph(ref):
    iters = np.unique(ref["iter"])
    first = int(iters.min())
    num_steps = int(iters.max()) - first + 1
    if len(iters) != num_steps:
        sys.exit(f"reference iterations not contiguous: {len(iters)} distinct, span {num_steps}")
    tasks = sorted({int(t) for t in ref["task_pos"]})
    producers = defaultdict(set)
    dep_event = {}
    for r in ref:
        pos = int(r["task_pos"])
        if int(r["trig_event"]) != EVENT_INVALID_ID:
            producers[int(r["trig_event"])].add(pos)
        dep_event[pos] = int(r["dep_event"])
    deps = []
    for t in tasks:
        d = sorted(producers.get(dep_event[t], set()) - {t}) \
            if dep_event[t] != EVENT_INVALID_ID else []
        deps.append({"id": t, "deps": d})
    return {"num_steps": num_steps, "cross_step": "none", "tasks": deps}, first


def to_b1(rec, first):
    out = np.zeros(len(rec), dtype=checker.TASK_RECORD_DTYPE)
    out["start_ns"] = rec["start_ns"]
    out["end_ns"] = rec["end_ns"]
    out["task_id"] = rec["task_pos"]
    out["step"] = (rec["iter"].astype(np.int64) - first).astype(np.uint32)
    out["launch_id"] = rec["launch"]
    out["sm_id"] = rec["sm"]
    out["worker_id"] = rec["worker"]
    return out


def keys(rec):
    return (rec["iter"].astype(np.int64) << 32) | rec["task_pos"].astype(np.int64)


def exactly_once_full(rec, ref_keys):
    """Vectorised exactly-once over the WHOLE run (the B1 pass below may only see a window)."""
    u, c = np.unique(keys(rec), return_counts=True)
    dup = u[c > 1]
    missing = np.setdiff1d(ref_keys, u)
    extra = np.setdiff1d(u, ref_keys)
    fmt = lambda k: f"step {int(k >> 32)} task {int(k & 0xffffffff)}"
    ok = not (len(dup) or len(missing) or len(extra))
    print(f"  full-run exactly-once: {len(u)} distinct (step,task); expected {len(ref_keys)}; "
          f"{len(missing)} missing, {len(dup)} run more than once, {len(extra)} unexpected"
          f" -> {'ok' if ok else 'FAIL'}")
    for label, arr in (("missing", missing), ("duplicate", dup), ("unexpected", extra)):
        for k in arr[:5]:
            print(f"    {label}: {fmt(k)}")
    return ok


def check_one(name, path, graph, first, tol, keep_dir, ref_keys, window):
    rec, info = load(path)
    g = dict(graph)
    ok_full = True
    if info:
        if info["count"] > info["capacity"]:
            print(f"  trace overflow: {info['count']} records, capacity {info['capacity']}")
            ok_full = False
    ok_full &= exactly_once_full(rec, ref_keys)
    if window:
        a, b = window
        sel = (rec["iter"].astype(np.int64) - first >= a) & (rec["iter"].astype(np.int64) - first < b)
        rec = rec[sel]
        first = first + a
        g["num_steps"] = b - a
        print(f"  B1 pass limited to steps {a}..{b - 1} ({len(rec)} records)")
    elif info:
        g["log_count"], g["log_capacity"] = info["count"], info["capacity"]
    b1 = to_b1(rec, first)
    if keep_dir:
        os.makedirs(keep_dir, exist_ok=True)
        stem = os.path.join(keep_dir, name)
        b1.tofile(stem + ".task_log.bin")
        json.dump(g, open(stem + ".task_graph.json", "w"))
    rep = checker.check(b1, g, tolerance_ns=tol)
    good = rep.ok and ok_full
    print(f"=== {name}: {'PASS' if good else 'FAIL'}")
    rep.print()
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tolerance-ns", type=int, default=0)
    ap.add_argument("--out", default=None, help="keep B1-format task_log.bin/task_graph.json here")
    ap.add_argument("--window", nargs=2, type=int, default=None, metavar=("FIRST", "END"),
                    help="run the (slow, pure python) B1 pass only on steps FIRST..END-1; the "
                         "exactly-once check always covers the whole run")
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    ref, _ = load(a.ref)
    graph, first = build_graph(ref)
    ref_keys = np.unique(keys(ref))
    w = tuple(a.window) if a.window else None
    ok = check_one("REFERENCE", a.ref, graph, first, a.tolerance_ns, a.out, ref_keys, w)
    for p in a.runs:
        ok &= check_one(os.path.basename(p).split(".trace")[0], p, graph, first, a.tolerance_ns,
                        a.out, ref_keys, w)
    print("TRACE CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
