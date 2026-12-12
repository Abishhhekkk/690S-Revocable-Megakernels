"""A5 performance measurements on MPK: yield latency, resume call, and the end-to-end cost of
each yield + resume cycle (relaunch + lost work), with repetitions.

For N in --yields-list, run the same decode with N yields spread over the run and no pause,
--reps times, in shuffled order. Cost per cycle = slope of total time vs N (least squares
over all runs, with its standard error). Every run's output is compared with a no-yield
reference on rows that are deterministic. MPK_YIELD_MODE (task | drain) is read at init.

    python e2e/a5_overhead.py compile --model Qwen/Qwen3-8B --batch 1 --cache results/kernel_cache_a4
    MPK_YIELD_MODE=task python e2e/a5_overhead.py run --cache results/kernel_cache_a4 --csv a5.csv
"""
import argparse
import csv
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partial_yield import (REPO, KernelCfg, MPKKernel, check_patched_mpk,  # noqa: E402
                           kernel_dir, load_shared, prompt_ids, stage)


def cfg_of(a):
    return KernelCfg("background", batch=a.batch, batch_tokens=max(a.batch, 8), max_seq=a.seq)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def fit(points):
    """Least-squares slope/intercept of (x, y) and the slope's standard error."""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    c = my - b * mx
    res = sum((y - (c + b * x)) ** 2 for x, y in points)
    se = (res / (n - 2) / sxx) ** 0.5 if n > 2 else float("nan")
    return b, c, se


def cmd_compile(a):
    check_patched_mpk()
    cfg = cfg_of(a)
    shared = load_shared(a.model, cfg)
    out = kernel_dir(a.cache, cfg, a.model)
    if os.path.exists(os.path.join(out, "COMPILED_OK")):
        print(f"cached in {out}")
        return
    k = MPKKernel(shared, cfg).compile(out)
    print(f"compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
    k.finalize()
    open(os.path.join(out, "COMPILED_OK"), "w").close()


def cmd_run(a):
    check_patched_mpk()
    mode = os.environ.get("MPK_YIELD_MODE", "task")
    cfg = cfg_of(a)
    shared = load_shared(a.model, cfg)
    k = MPKKernel(shared, cfg).load(kernel_dir(a.cache, cfg, a.model))
    rows = [prompt_ids(shared.tokenizer, a.prompt, 100 + r) for r in range(cfg.batch)]
    tag = f"{a.model.split('/')[-1]} b{a.batch} {mode}"

    def plain():
        stage(k, rows)
        return k.run(), k.outputs()

    plain()                                                         # warm-up
    refs = [plain() for _ in range(3)]
    ref = refs[0][1]
    det_rows = [r for r in range(cfg.batch) if all(o[r] == ref[r] for _, o in refs)]
    T0 = statistics.median(t for t, _ in refs)
    print(f"[{tag}] no-yield run {T0:.1f} ms; deterministic rows {len(det_rows)}/{cfg.batch}", flush=True)

    rng = random.Random(a.seed)
    order = [(n, rep) for rep in range(a.reps) for n in a.yields_list]
    rng.shuffle(order)
    runs = []
    for n, rep in order:
        times = sorted(rng.uniform(0.03, 0.92) * T0 / 1000 for _ in range(n))
        stage(k, rows)
        t0 = time.perf_counter()
        k.launch()
        ys, rs = [], []
        for tt in times:
            dt = t0 + tt - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            ok, ms = k.yield_now()
            if not ok:
                break
            ys.append(ms)
            rs.append(k.resume())
        k.wait()
        total = (time.perf_counter() - t0) * 1000
        out = k.outputs()
        runs.append(dict(model=a.model, batch=a.batch, mode=mode, yields_requested=n,
                         yields_done=len(ys), rep=rep, total_ms=total,
                         yield_ms_median=statistics.median(ys) if ys else None,
                         yield_ms_max=max(ys) if ys else None,
                         resume_call_ms_median=statistics.median(rs) if rs else None,
                         output_identical=all(out[r] == ref[r] for r in det_rows),
                         yield_ms_all=ys, resume_call_ms_all=rs))
        print(f"[{tag}] N={n:3d} rep {rep}: {len(ys):3d} yields, {total:7.1f} ms, "
              f"identical {runs[-1]['output_identical']}", flush=True)

    pts = [(r["yields_done"], r["total_ms"]) for r in runs]
    slope, icpt, se = fit(pts)
    ys = [y for r in runs for y in r["yield_ms_all"]]
    rs = [x for r in runs for x in r["resume_call_ms_all"]]
    by_n = {}
    for n in a.yields_list:
        ts = [r["total_ms"] for r in runs if r["yields_requested"] == n]
        by_n[n] = dict(median_ms=statistics.median(ts), min_ms=min(ts), max_ms=max(ts))
    S = dict(model=a.model, batch=a.batch, mode=mode, runs=len(runs), no_yield_ms=T0,
             cycle_cost_ms=slope, cycle_cost_se_ms=se, fit_intercept_ms=icpt,
             overhead_pct_per_100_yields=100 * slope * 100 / T0,
             yield_ms_p50=pct(ys, .5), yield_ms_p99=pct(ys, .99), yield_ms_max=max(ys) if ys else None,
             resume_call_ms_p50=pct(rs, .5), resume_call_ms_max=max(rs) if rs else None,
             total_yields=len(ys), det_rows=len(det_rows),
             output_identical=f"{sum(r['output_identical'] for r in runs)}/{len(runs)}",
             total_ms_by_yields={str(n): round(v["median_ms"], 1) for n, v in by_n.items()})
    print("RESULT " + json.dumps(S), flush=True)

    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as f:
            w = csv.writer(f)
            cols = ["model", "batch", "mode", "yields_requested", "yields_done", "rep", "total_ms",
                    "yield_ms_median", "yield_ms_max", "resume_call_ms_median", "output_identical"]
            if new:
                w.writerow(cols)
            for r in runs:
                w.writerow([r[c] for c in cols])
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(dict(summary=S, args=vars(a), runs=runs), f, indent=1)
    k.finalize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["compile", "run"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache_a4"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--prompt", type=int, default=32)
    p.add_argument("--yields-list", type=lambda s: [int(x) for x in s.split(",")],
                   default=[0, 5, 10, 25, 50, 100])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csv", default="")
    p.add_argument("--out", default="")
    a = p.parse_args()
    dict(compile=cmd_compile, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
