import argparse
import heapq
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policy import Action, Costs, FixedPolicy, SlackPolicy, actions, predict


def load_urgent(path):
    reqs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("cls") == "urgent":
                reqs.append(dict(id=r.get("id", len(reqs)), arrival_ms=r["arrival_s"] * 1000,
                                 prompt_len=r["prompt_len"], output_len=r["output_len"],
                                 deadline_ms=r.get("deadline_ms")))
    return sorted(reqs, key=lambda r: r["arrival_ms"])


def generate(workload_dir, preset, seed, duration, urgent_rate, deadline_ms):
    sys.path.insert(0, workload_dir)
    import gen
    with open(os.path.join(workload_dir, "configs", preset + ".json")) as f:
        cfg = json.load(f)
    u = cfg["classes"]["urgent"]
    if urgent_rate is not None and u["arrival"].get("type") == "poisson":
        u["arrival"]["rate"] = urgent_rate
    if deadline_ms is not None:
        u["deadline_ms"] = deadline_ms
    out = gen.generate(cfg, seed=seed, duration=duration)
    reqs = out[1] if isinstance(out, tuple) else out
    res = []
    for i, r in enumerate(reqs):
        if r["cls"] == "urgent":
            res.append(dict(id=r.get("id", i), arrival_ms=r["arrival_s"] * 1000, prompt_len=r["prompt_len"],
                            output_len=r["output_len"], deadline_ms=r.get("deadline_ms")))
    return res


def simulate(c, policy, reqs, deadline_type, horizon_ms=None):
    horizon = horizon_ms or (reqs[-1]["arrival_ms"] + 4 * c.batch_ms if reqs else 4 * c.batch_ms)
    t = 0.0
    progress = 0.0
    rate = 1.0
    batches = 0
    queue = []
    i = 0
    cur = None
    waiting = None
    recs = []
    counts = {}

    def dispatch(req):
        nonlocal cur, rate, waiting, progress
        a, _ = policy.decide(req, t, c.batch_ms - progress, [q[2] for q in queue])
        counts[str(a)] = counts.get(str(a), 0) + 1
        if a.kind == "none":
            waiting = (req, a)
            return
        if a.kind == "full":
            start = t + c.yield_ms
            rate = 0.0
            overhead = c.resume_ms
            w = c.n
        else:
            start = t + c.release_ms
            rate = c.bg_fraction(a.release)
            overhead = c.restore_ms
            w = a.workers
        cur = dict(req=req, action=a, ttft=start + c.ttft_ms(req["prompt_len"], w),
                   end=start + c.urgent_ms(req["prompt_len"], req["output_len"], w), overhead=overhead)

    def boundary_start(req, a):
        nonlocal cur, rate
        rate = 0.0
        cur = dict(req=req, action=a, ttft=t + c.ttft_ms(req["prompt_len"], c.n), boundary=True,
                   end=t + c.urgent_ms(req["prompt_len"], req["output_len"], c.n), overhead=0.0)

    def finish(ev_t):
        nonlocal cur, rate, progress
        r = cur["req"]
        recs.append(dict(id=r["id"], action=str(cur["action"]), arrival_ms=r["arrival_ms"],
                         ttft_ms=cur["ttft"] - r["arrival_ms"], latency_ms=ev_t - r["arrival_ms"],
                         deadline_ms=r["deadline_ms"]))
        progress -= cur["overhead"]
        rate = 1.0
        cur = None

    while True:
        nxt_arr = reqs[i]["arrival_ms"] if i < len(reqs) else math.inf
        nxt_end = cur["end"] if cur else math.inf
        nxt_batch = t + (c.batch_ms - progress) / rate if rate > 0 else math.inf
        t_next = min(nxt_arr, nxt_end, nxt_batch)
        if t_next == math.inf or (t_next > horizon and not cur and not queue and waiting is None and i >= len(reqs)):
            end = max(t, horizon)
            progress += (end - t) * rate
            t = end
            break
        progress += (t_next - t) * rate
        t = t_next
        if t_next == nxt_end:
            was_boundary = cur.get("boundary", False)
            finish(t)
            if queue and was_boundary:
                boundary_start(heapq.heappop(queue)[2], Action("none"))
            elif queue:
                dispatch(heapq.heappop(queue)[2])
        elif t_next == nxt_batch:
            batches += 1
            progress = 0.0
            if waiting is not None:
                req, a = waiting
                waiting = None
                boundary_start(req, a)
        else:
            r = reqs[i]
            i += 1
            if hasattr(policy, "observe_arrival"):
                policy.observe_arrival(r["arrival_ms"])
            dl = r["deadline_ms"] if r["deadline_ms"] is not None else math.inf
            heapq.heappush(queue, (r["arrival_ms"] + dl, r["id"], r))
            if cur is None and waiting is None:
                dispatch(heapq.heappop(queue)[2])
    bg_done = batches + max(0.0, progress) / c.batch_ms
    bg_alone = t / c.batch_ms
    metric = "ttft_ms" if deadline_type == "ttft" else "latency_ms"
    met = [r for r in recs if r["deadline_ms"] is None or r[metric] <= r["deadline_ms"]]
    lat = sorted(r[metric] for r in recs)
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None
    return dict(policy=policy.name, urgent=len(recs), deadline_met=len(met) / len(recs) if recs else None,
                p50_ms=pct(0.5), p99_ms=pct(0.99), bg_throughput=bg_done / bg_alone if bg_alone else None,
                actions=counts, records=recs)


def policies(c, deadline_type, margin, risk):
    ps = [FixedPolicy(c, a, deadline_type, margin) for a in actions(c)]
    ps.append(SlackPolicy(c, deadline_type, margin, risk=risk))
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=os.path.join(HERE, "costs_1.7b.json"))
    ap.add_argument("--workload", default=None, help="request JSONL from workload/gen.py")
    ap.add_argument("--workload-dir", default=os.path.join(HERE, "..", "..", "workload"))
    ap.add_argument("--preset", default="poisson")
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4])
    ap.add_argument("--deadline-ms", type=float, nargs="+", default=[None],
                    help="urgent deadline(s); omit to use the preset's value")
    ap.add_argument("--deadline-type", choices=["completion", "ttft"], default="ttft")
    ap.add_argument("--margin-ms", type=float, default=2.0)
    ap.add_argument("--risk", type=float, default=0.1, help="max probability of another arrival during a slower action")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = Costs(a.costs)
    runs = []
    for dl in a.deadline_ms:
        if a.workload:
            reqs = load_urgent(a.workload)
            if dl is not None:
                reqs = [dict(r, deadline_ms=dl) for r in reqs]
            runs.append((None, reqs))
        else:
            runs += [(r, generate(a.workload_dir, a.preset, a.seed, a.duration, r, dl)) for r in a.rates]
    rows = []
    for rate, reqs in runs:
        dl = reqs[0]["deadline_ms"] if reqs else None
        print(f"\n=== {c.raw['model']}  urgent rate {rate if rate is not None else 'trace'}/s  {len(reqs)} urgent  "
              f"deadline {dl} ms ({a.deadline_type})")
        print(f"{'policy':16s} {'met':>6s} {'p50 ms':>9s} {'p99 ms':>9s} {'bg thru':>8s}  actions")
        for pol in policies(c, a.deadline_type, a.margin_ms, a.risk):
            res = simulate(c, pol, reqs, a.deadline_type)
            res.update(rate=rate, deadline_ms=dl, deadline_type=a.deadline_type)
            rows.append({k: v for k, v in res.items() if k != "records"})
            met = f"{100 * res['deadline_met']:.1f}%" if res["deadline_met"] is not None else "-"
            print(f"{res['policy']:16s} {met:>6s} {res['p50_ms']:9.1f} {res['p99_ms']:9.1f} "
                  f"{res['bg_throughput']:8.3f}  {res['actions']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
