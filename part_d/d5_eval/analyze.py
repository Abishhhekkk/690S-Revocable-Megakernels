"""Summarize a D5 sweep directory: one row per (model, config, rate, policy), requests pooled over seeds."""
import collections
import csv
import glob
import json
import os
import sys


def pct(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else float("nan")


def load(d):
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            R = json.load(open(p))
        except (json.JSONDecodeError, OSError):
            continue
        if "urgent" not in R or "requests" not in R:
            continue
        rate = "bursty" if R["config"] == "bursty" else R["urgent_rate"]
        groups[(R["model"], R["config"], rate, R["policy"])].append(R)
    return groups


def summarize(groups):
    rows = []
    for (model, cfg, rate, pol), runs in groups.items():
        reqs = [q for R in runs for q in R["requests"] if q["arrival_s"] < R["duration_s"]]
        dl = [q for q in reqs if q["met"] is not None]
        actions = collections.Counter(q["action"] for q in reqs)
        bg_done = sum(R["bg"]["batches_done"] for R in runs)
        rows.append(dict(
            model=model.split("/")[-1], config=cfg, rate=rate, policy=pol, seeds=len(runs),
            requests=len(reqs), arrived=sum(R["urgent"]["arrived"] for R in runs),
            ttft_p50=pct([q["ttft_ms"] for q in reqs], 0.5), ttft_p99=pct([q["ttft_ms"] for q in reqs], 0.99),
            latency_p50=pct([q["latency_ms"] for q in reqs], 0.5),
            latency_p99=pct([q["latency_ms"] for q in reqs], 0.99),
            deadline_ms=dl[0]["deadline_ms"] if dl else None,
            met=sum(q["met"] for q in dl) / len(dl) if dl else float("nan"),
            bg_tok_s=sum(R["bg"]["tokens_per_s"] for R in runs) / len(runs),
            bg_identical=f"{sum(R['bg']['batches_identical'] for R in runs)}/{bg_done}",
            actions=" ".join(f"{k}:{v}" for k, v in sorted(actions.items()))))
    order = {"wait": 0, "preempt": 1, "drain": 2, "partial": 3, "slack": 4}
    rows.sort(key=lambda r: (r["model"], r["config"], str(r["rate"]), order.get(r["policy"], 9)))
    return rows


def main():
    d = sys.argv[1]
    rows = summarize(load(d))
    if not rows:
        sys.exit(f"no run JSONs in {d}")
    alone = {}
    for r in rows:
        if r["policy"] == "wait":
            alone[(r["model"], r["config"], r["rate"])] = r["bg_tok_s"]
    hdr = f"{'model':10s} {'arrivals':8s} {'rate':>6s} {'policy':8s} {'n':>4s} {'TTFT p50':>9s} {'TTFT p99':>9s} " \
          f"{'lat p50':>8s} {'met':>6s} {'bg tok/s':>9s} {'vs wait':>7s} {'bg same':>9s}  actions"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        base = alone.get((r["model"], r["config"], r["rate"]))
        rel = f"{r['bg_tok_s'] / base:.3f}" if base else "-"
        print(f"{r['model']:10s} {r['config']:8s} {str(r['rate']):>6s} {r['policy']:8s} {r['requests']:4d} "
              f"{r['ttft_p50']:9.1f} {r['ttft_p99']:9.1f} {r['latency_p50']:8.1f} {100 * r['met']:5.1f}% "
              f"{r['bg_tok_s']:9.0f} {rel:>7s} {r['bg_identical']:>9s}  {r['actions']}")
        if r["requests"] != r["arrived"]:
            print(f"   WARNING: {r['arrived'] - r['requests']} urgent requests not served")
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {os.path.join(d, 'summary.csv')}  (deadline {next((r['deadline_ms'] for r in rows if r['deadline_ms']), None)} ms TTFT; "
          "met = share of requests whose first token arrived within it; 'vs wait' = background throughput "
          "relative to the wait policy in the same setting)")


if __name__ == "__main__":
    main()
