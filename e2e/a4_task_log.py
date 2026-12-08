"""A4 repeated-yield robustness on MPK, checked with the per-task execution log (patch 0006).

Each completed task is logged as (launch_id, task_id), task_id = iteration << 32 | position
in the task graph, written before the task triggers its event (so log order is a valid
completion order). The yield mode comes from MPK_YIELD_MODE (task | drain) at init.

    python e2e/a4_task_log.py compile --cache results/kernel_cache_a4
    MPK_YIELD_MODE=task python e2e/a4_task_log.py run --cache results/kernel_cache_a4 --yields 50

Checks per yield trial, against a no-yield control run with logging on:
  exactly_once   no (iteration, task) appears twice
  complete       the set of (iteration, task) equals the control's (nothing lost or extra)
  launches       yields + 1 distinct launch ids, each with some tasks
  iter_order     for every task position, iteration i completes before i+1 (only claimed
                 if the control satisfies it too)
  output         generated tokens identical to the control on deterministic rows
Writes a CSV log per run for the B1 checker when --log-dir is given.
"""
import argparse
import collections
import csv
import gzip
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


def split(tid):
    return tid >> 32, tid & 0xFFFFFFFF


def analyse(records):
    keys = [split(t) for _, t in records]
    cnt = collections.Counter(keys)
    dups = [k for k, c in cnt.items() if c > 1]
    per_launch = collections.Counter(l for l, _ in records)
    # iteration order per position: index of (i, p) must be below index of (i+1, p)
    first = {}
    bad_order = 0
    for idx, k in enumerate(keys):
        first.setdefault(k, idx)
    for (it, pos), idx in first.items():
        nxt = first.get((it + 1, pos))
        if nxt is not None and nxt < idx:
            bad_order += 1
    # launches must appear as contiguous blocks in increasing order
    seq = [l for l, _ in records]
    blocks = [seq[0]] if seq else []
    for l in seq[1:]:
        if l != blocks[-1]:
            blocks.append(l)
    return dict(n=len(records), unique=len(cnt), dups=dups, set=set(cnt), per_launch=dict(per_launch),
                bad_order=bad_order, launch_blocks_ok=blocks == sorted(set(seq)),
                iterations=len({k[0] for k in cnt}))


def write_csv(path, records):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "launch_id", "iteration", "position", "task_id"])
        for i, (l, t) in enumerate(records):
            it, pos = split(t)
            w.writerow([i, l, it, pos, t])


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
    if getattr(k.mpk, "enable_task_logging_func", None) is None:
        sys.exit("this MPK build has no task log (patch 0006)")
    rows = [prompt_ids(shared.tokenizer, a.prompt, 100 + r) for r in range(cfg.batch)]
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)

    def plain():
        stage(k, rows)
        return k.run(), k.outputs()

    # timing without logging (the kernel only checks a null pointer) ------------------------
    plain()
    t_off = [plain()[0] for _ in range(a.timing_runs)]

    k.mpk.enable_task_logging(a.capacity)
    k.mpk.collect_task_log()                           # start empty

    def control():
        t, out = plain()
        log = k.mpk.collect_task_log()
        assert not log["overflow"], "log overflow: raise --capacity"
        return t, out, log["records"]

    ctl = [control() for _ in range(a.control_runs)]
    t_on = [t for t, _, _ in ctl]
    ref_out = ctl[0][1]
    det_rows = [r for r in range(cfg.batch) if all(o[r] == ref_out[r] for _, o, _ in ctl)]
    C = [analyse(rec) for _, _, rec in ctl]
    ctl_set = C[0]["set"]
    R = dict(args=vars(a), yield_mode=mode, det_rows=det_rows,
             ms_logging_off=statistics.median(t_off), ms_logging_on=statistics.median(t_on),
             control=[dict(n=c["n"], unique=c["unique"], dups=len(c["dups"]), iterations=c["iterations"],
                           bad_order=c["bad_order"], same_set_as_first=c["set"] == ctl_set) for c in C])
    print(f"[{mode}] control: {C[0]['n']} tasks, {C[0]['iterations']} iterations, "
          f"dups {[len(c['dups']) for c in C]}, same set {[c['set'] == ctl_set for c in C]}, "
          f"iter-order violations {[c['bad_order'] for c in C]}; "
          f"time logging off {R['ms_logging_off']:.1f} ms / on {R['ms_logging_on']:.1f} ms", flush=True)
    if a.log_dir:
        write_csv(os.path.join(a.log_dir, f"{mode}_control.csv.gz"), ctl[0][2])
    order_claim = all(c["bad_order"] == 0 for c in C)

    rng = random.Random(a.seed)
    bg_ms = R["ms_logging_on"]
    trials = []
    for t in range(a.trials):
        stage(k, rows)
        k.launch()
        done, ys = 0, []
        while done < a.yields:
            time.sleep(rng.uniform(0.2, 1.8) * bg_ms / (a.yields + 1) / 1000)
            ok, ms = k.yield_now()
            if not ok:
                break                                  # finished before the yield landed
            ys.append(ms)
            done += 1
            k.resume()
        k.wait()
        out = k.outputs()
        log = k.mpk.collect_task_log()
        rec = log["records"]
        A = analyse(rec)
        missing, extra = ctl_set - A["set"], A["set"] - ctl_set
        r = dict(yields=done, yield_ms_median=statistics.median(ys) if ys else None,
                 yield_ms_max=max(ys) if ys else None, overflow=log["overflow"],
                 n=A["n"], dups=len(A["dups"]), dup_examples=[list(d) for d in A["dups"][:5]],
                 missing=len(missing), missing_examples=[list(m) for m in sorted(missing)[:5]],
                 extra=len(extra), launches=len(A["per_launch"]),
                 empty_launches=done + 1 - len(A["per_launch"]),
                 launch_blocks_ok=A["launch_blocks_ok"], bad_order=A["bad_order"],
                 output_identical=all(out[i] == ref_out[i] for i in det_rows))
        r["pass"] = (not r["overflow"] and r["dups"] == 0 and r["missing"] == 0 and r["extra"] == 0
                     and r["launches"] == done + 1 and r["launch_blocks_ok"] and r["output_identical"]
                     and (r["bad_order"] == 0 or not order_claim))
        trials.append(r)
        if a.log_dir and t == 0:
            write_csv(os.path.join(a.log_dir, f"{mode}_trial{t}.csv.gz"), rec)
        print(f"[{mode}] trial {t}: {done} yields (median {r['yield_ms_median'] or 0:.2f} ms), "
              f"{r['n']} tasks over {r['launches']} launches | dups {r['dups']} missing {r['missing']} "
              f"extra {r['extra']} iter-order {r['bad_order']} output_identical {r['output_identical']} "
              f"-> {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    R["trials"] = trials
    S = dict(yield_mode=mode, trials=len(trials), passed=sum(r["pass"] for r in trials),
             total_yields=sum(r["yields"] for r in trials),
             tasks_per_run=C[0]["n"], dups=sum(r["dups"] for r in trials),
             missing=sum(r["missing"] for r in trials), extra=sum(r["extra"] for r in trials),
             iter_order_checked=order_claim,
             output_identical=f"{sum(r['output_identical'] for r in trials)}/{len(trials)}",
             det_rows=len(det_rows), ms_logging_off=R["ms_logging_off"], ms_logging_on=R["ms_logging_on"])
    R["summary"] = S
    print("RESULT " + json.dumps(S), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(R, f, indent=1)
    k.finalize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["compile", "run"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache_a4"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--prompt", type=int, default=32)
    p.add_argument("--yields", type=int, default=50)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--control-runs", type=int, default=2)
    p.add_argument("--timing-runs", type=int, default=3)
    p.add_argument("--capacity", type=int, default=16 << 20, help="log entries (16 bytes each)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="")
    p.add_argument("--out", default="")
    a = p.parse_args()
    dict(compile=cmd_compile, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
