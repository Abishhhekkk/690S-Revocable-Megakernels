import argparse
import collections
import json
import os
import random
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "part_d"))
sys.path.insert(0, os.path.join(REPO, "workload"))
sys.path.insert(0, os.path.join(REPO, "part_d", "d3_policy"))
import torch
import gen
from common.mpk_runner import (KernelCfg, MPKKernel, allocate_kv_cache,
                               check_patched_mpk, kernel_dir, load_shared)
from policy import Costs, SlackPolicy

TEXT = ("Item {i}: the quick brown fox jumps over the lazy dog while the committee reviews "
        "the quarterly report on infrastructure spending. ")


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    return bg, ur


def release_for(w):
    return w + -(-w // 8)


def small_cfgs(a):
    return {w: KernelCfg(f"urgent_w{w}", batch=1, batch_tokens=8, max_seq=a.urgent_seq,
                         num_workers=w, num_schedulers=4 * -(-w // 8)) for w in a.partial_workers}


def prompt_ids(tok, n, salt):
    ids = tok("".join(TEXT.format(i=salt * 1000 + i) for i in range(n // 8 + 4))).input_ids
    return ids[:n]


def stage(k, rows):
    k.tokens.zero_()
    for r, ids in enumerate(rows):
        k.tokens[r, :len(ids)] = torch.tensor(ids, device="cuda")
    k.prompt_lengths.copy_(torch.tensor([len(x) for x in rows], dtype=torch.int32))
    k.step.zero_()
    k.reset_requests()


def gen_tokens(k):
    return sum(len(o) for o in k.outputs())


def cmd_compile(a):
    check_patched_mpk()
    bg, ur = cfgs(a)
    shared = load_shared(a.model, bg)
    for cfg in (bg, ur, *small_cfgs(a).values()):
        out = kernel_dir(a.cache, cfg, a.model)
        if os.path.exists(os.path.join(out, "COMPILED_OK")):
            print(f"{cfg.name}: cached in {out}")
            continue
        kv = None if cfg.name == "background" else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv).compile(out)
        print(f"{cfg.name}: compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
        k.finalize()
        open(os.path.join(out, "COMPILED_OK"), "w").write("ok\n")


def urgent_arrivals(a):
    cfg = json.load(open(gen.PRESET_DIR / f"{a.config}.json")) if not a.config.endswith(".json") \
        else json.load(open(a.config))
    cfg["duration_s"] = a.duration
    if a.urgent_rate is not None:
        cfg["classes"]["urgent"]["arrival"] = {"type": "poisson", "rate": a.urgent_rate}
    if a.deadline_ms is not None:
        cfg["classes"]["urgent"]["deadline_ms"] = a.deadline_ms
    if a.urgent_rate == 0:
        return cfg, []
    _, reqs = gen.generate(cfg, seed=a.seed)
    hi = a.urgent_seq - 8
    return cfg, [(r["arrival_s"], max(1, min(r["prompt_len"], hi)), r["id"], r.get("deadline_ms"))
                 for r in reqs if r["cls"] == "urgent"]


def cmd_run(a):
    if not check_patched_mpk():
        sys.exit("needs the patched MPK (mpk/setup_mpk.sh)")
    mode = os.environ.get("MPK_YIELD_MODE", "task")
    want = "drain" if a.policy == "drain" else "task"
    if a.policy == "kill":
        sys.exit("kill: needs an MPK call to discard a checkpoint (not implemented yet)")
    if a.policy in ("preempt", "drain", "partial", "slack") and mode != want:
        sys.exit(f"policy {a.policy} needs MPK_YIELD_MODE={want} (got {mode})")
    if a.policy in ("partial", "slack") and not a.partial_workers:
        sys.exit(f"policy {a.policy} needs --partial-workers")
    bg_cfg, ur_cfg = cfgs(a)
    shared = load_shared(a.model, bg_cfg)
    bg = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    _, ur_kv = allocate_kv_cache(shared, ur_cfg)
    ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
    small = {}
    if a.policy in ("partial", "slack"):
        if not hasattr(bg.mpk, "partial_yield"):
            sys.exit("partial yield needs patch 0005 (mpk/setup_mpk.sh)")
        for w, cfg in small_cfgs(a).items():
            if release_for(w) > bg.num_schedulers:
                sys.exit(f"{w} workers need {release_for(w)} released SMs; at most {bg.num_schedulers}")
            small[w] = MPKKernel(shared, cfg, allocate_kv_cache(shared, cfg)[1]).load(kernel_dir(a.cache, cfg, a.model))
    policy = None
    if a.policy == "slack":
        costs = Costs(a.costs)
        costs.partial_options = [o for o in costs.partial_options
                                 if o["workers"] in small and o["release"] == release_for(o["workers"])]
        policy = SlackPolicy(costs, deadline_type="ttft", margin_ms=a.margin_ms, risk=a.risk)
    tok = shared.tokenizer
    sb, su = torch.cuda.Stream(), torch.cuda.Stream()

    bg_rows = [prompt_ids(tok, a.bg_prompt, r) for r in range(a.bg_batch)]
    per_batch = a.bg_batch * (a.bg_seq - a.bg_prompt)
    wl_cfg, arrivals = urgent_arrivals(a)
    print(f"policy={a.policy} yield_mode={mode} urgent arrivals={len(arrivals)} in {a.duration} s "
          f"(rate {a.urgent_rate}); background batch {a.bg_batch} x {a.bg_seq - a.bg_prompt} tokens"
          + (f"; partial kernels {sorted(small)}" if small else ""), flush=True)

    stage(bg, bg_rows); bg_ms = bg.run(); bg_ref = bg.outputs()
    stage(bg, bg_rows); bg_ms = bg.run()
    ur_alone = {}
    for L in sorted({x[1] for x in arrivals})[:3] or [16]:
        stage(ur, [prompt_ids(tok, L, 999)]); ur.run()
        stage(ur, [prompt_ids(tok, L, 999)]); ur_alone[L] = ur.run()
    print(f"background batch alone {bg_ms:.0f} ms; urgent alone {ur_alone}", flush=True)

    S = dict(batches_done=0, batches_ok=0, tokens=0, killed_tokens=0, yields=[], resumes=[], releases=[])
    urgent = []
    pending = collections.deque()
    deferred = collections.deque()
    nxt = 0
    ev = None

    def mark_bg():
        nonlocal ev
        ev = torch.cuda.Event()
        ev.record(sb)

    def bg_start():
        stage(bg, bg_rows)
        with torch.cuda.stream(sb):
            bg.launch()
        mark_bg()

    def bg_resume():
        t_r = time.perf_counter()
        with torch.cuda.stream(sb):
            bg.resume()
        mark_bg()
        S["resumes"].append((time.perf_counter() - t_r) * 1e3)

    def bg_finished():
        nonlocal ev
        S["batches_done"] += 1
        S["tokens"] += per_batch
        S["batches_ok"] += int(bg.outputs() == bg_ref)
        ev = None

    def bg_remaining_ms():
        st, pl = bg.step.cpu(), bg.prompt_lengths.cpu()
        done = int((st - pl).clamp(min=0).sum())
        return max(0.0, 1 - done / per_batch) * bg_ms

    def take_due(t0):
        nonlocal nxt
        now = time.perf_counter() - t0
        new = []
        while nxt < len(arrivals) and arrivals[nxt][0] <= now:
            new.append(arrivals[nxt]); nxt += 1
        return new

    def run_urgent(k, L, rid, t0):
        stage(k, [prompt_ids(tok, L, rid)])
        t_s = time.perf_counter() - t0
        with torch.cuda.stream(su):
            k.launch()
            fin = torch.cuda.Event()
            fin.record(su)
        t_f = None
        while True:
            done = fin.query()
            if t_f is None and int(k.step[0].item()) >= L:
                t_f = time.perf_counter() - t0
            if done:
                break
            time.sleep(a.poll_us / 1e6)
        k.wait()
        t_e = time.perf_counter() - t0
        return t_s, (t_f if t_f is not None else t_e), t_e

    def serve(t0, k=None, action="full"):
        k = k or ur
        while True:
            pending.extend(take_due(t0))
            if not pending:
                return
            t_arr, L, rid, dl = pending.popleft()
            t_s, t_f, t_e = run_urgent(k, L, rid, t0)
            ttft = (t_f - t_arr) * 1e3
            urgent.append(dict(id=rid, prompt_len=L, arrival_s=t_arr, start_s=t_s, first_s=t_f, done_s=t_e,
                               wait_ms=(t_s - t_arr) * 1e3, ttft_ms=ttft, latency_ms=(t_e - t_arr) * 1e3,
                               service_ms=(t_e - t_s) * 1e3, tokens=len(k.outputs()[0]), deadline_ms=dl,
                               met=None if dl is None else ttft <= dl, action=action))

    def stop_bg():
        yielded, ms = bg.yield_now()
        if yielded:
            S["yields"].append(ms)
            return True
        bg_finished()
        return False

    def release(n):
        try:
            ms = bg.mpk.partial_yield([2 * s + 1 for s in range(n)]) * 1e3
        except RuntimeError:
            bg.wait(); bg_finished()
            return False
        S["releases"].append(ms)
        return True

    def preempt_with(t0, kind, w=0):
        if kind == "full":
            stopped = stop_bg()
            serve(t0, ur, "full")
            bg_resume() if stopped else bg_start()
            return
        if not release(release_for(w)):
            serve(t0, ur, "idle")
            bg_start()
            return
        serve(t0, small[w], f"partial{w}")
        if stop_bg():
            bg_resume()
        else:
            bg_start()

    def req(x):
        t_arr, L, _, dl = x
        return dict(prompt_len=L, output_len=a.urgent_seq - L, deadline_ms=dl, arrival_ms=t_arr * 1e3)

    t0 = time.perf_counter()
    bg_start()
    while True:
        now = time.perf_counter() - t0
        running = ev is not None
        if running and ev.query():
            bg.wait(); bg_finished(); running = False
        due = nxt < len(arrivals) and arrivals[nxt][0] <= now
        if now >= a.duration:
            break
        if a.policy == "slack":
            if not running:
                pending.extend(deferred); deferred.clear()
                serve(t0, ur, "wait")
                bg_start()
                continue
            if due:
                chosen = None
                for x in take_due(t0):
                    policy.observe_arrival(x[0] * 1e3)
                    act, _ = policy.decide(req(x), (time.perf_counter() - t0) * 1e3, bg_remaining_ms(),
                                           [req(y) for y in deferred])
                    deferred.append(x)
                    if act.kind != "none" and chosen is None:
                        chosen = act
                if chosen is not None:
                    pending.extend(deferred); deferred.clear()
                    preempt_with(t0, chosen.kind, chosen.workers)
                continue
            time.sleep(a.poll_us / 1e6)
            continue
        if due and (not running or a.policy != "wait"):
            if running and a.policy == "partial":
                preempt_with(t0, "partial", max(small))
                continue
            if running:
                stopped = stop_bg()
                if stopped and a.policy == "kill":
                    S["killed_tokens"] += gen_tokens(bg)
            else:
                stopped = False
            serve(t0, ur, a.policy if stopped else "wait" if a.policy == "wait" else "idle")
            if stopped and a.policy in ("preempt", "drain"):
                bg_resume()
            else:
                bg_start()
            continue
        if not running:
            if a.policy == "wait":
                serve(t0, ur, "wait")
            bg_start()
            continue
        time.sleep(a.poll_us / 1e6)

    if ev is not None:
        waiting = a.policy == "wait" or (a.policy == "slack" and deferred)
        if waiting and (pending or deferred or (nxt < len(arrivals) and arrivals[nxt][0] < a.duration)):
            bg.wait(); bg_finished()
        else:
            if stop_bg():
                S["tokens"] += gen_tokens(bg)
    pending.extend(deferred); deferred.clear()
    serve(t0, ur, "idle")
    t_end = time.perf_counter() - t0
    arrived = [x for x in arrivals if x[0] < a.duration]
    served = [u for u in urgent if u["arrival_s"] < a.duration]

    def pcts(key):
        xs = sorted(u[key] for u in served)
        q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else None
        return xs, q

    lat, pct = pcts("latency_ms")
    ttfts, tq = pcts("ttft_ms")
    with_dl = [u for u in served if u["met"] is not None]
    R = dict(policy=a.policy, yield_mode=mode, model=a.model, urgent_rate=a.urgent_rate,
             duration_s=a.duration, elapsed_s=t_end, config=a.config, seed=a.seed,
             gpu=torch.cuda.get_device_name(0), partial_workers=sorted(small),
             costs=a.costs if policy else None,
             bg=dict(batch=a.bg_batch, seq=a.bg_seq, prompt=a.bg_prompt, alone_ms=bg_ms,
                     batches_done=S["batches_done"], batches_identical=S["batches_ok"],
                     tokens=S["tokens"], killed_tokens=S["killed_tokens"],
                     tokens_per_s=S["tokens"] / t_end),
             urgent=dict(arrived=len(arrived), served=len(served), alone_ms=ur_alone,
                         latency_ms_mean=statistics.mean(lat) if lat else None,
                         latency_ms_p50=pct(0.5), latency_ms_p90=pct(0.9), latency_ms_p99=pct(0.99),
                         latency_ms_max=lat[-1] if lat else None,
                         wait_ms_mean=statistics.mean(u["wait_ms"] for u in served) if served else None,
                         ttft_ms_p50=tq(0.5), ttft_ms_p90=tq(0.9), ttft_ms_p99=tq(0.99),
                         deadline_met=(sum(u["met"] for u in with_dl) / len(with_dl)) if with_dl else None,
                         actions=dict(collections.Counter(u["action"] for u in served))),
             yields=dict(n=len(S["yields"]), mean_ms=statistics.mean(S["yields"]) if S["yields"] else None,
                         max_ms=max(S["yields"]) if S["yields"] else None),
             releases=dict(n=len(S["releases"]), mean_ms=statistics.mean(S["releases"]) if S["releases"] else None,
                           max_ms=max(S["releases"]) if S["releases"] else None),
             resume_ms_mean=statistics.mean(S["resumes"]) if S["resumes"] else None,
             requests=urgent, workload=wl_cfg)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1)
    u = R["urgent"]
    met = "-" if u["deadline_met"] is None else f"{u['deadline_met'] * 100:.1f}%"
    print(f"RESULT policy={a.policy} rate={a.urgent_rate}: urgent {u['served']}/{u['arrived']} "
          f"ttft p50 {u['ttft_ms_p50'] or 0:.1f} p99 {u['ttft_ms_p99'] or 0:.1f} ms, deadline met {met} | "
          f"latency p50 {u['latency_ms_p50'] or 0:.1f} p99 {u['latency_ms_p99'] or 0:.1f} "
          f"max {u['latency_ms_max'] or 0:.1f} ms | background {R['bg']['tokens_per_s']:.0f} tok/s "
          f"({S['batches_ok']}/{S['batches_done']} batches identical, {S['killed_tokens']} tokens killed) "
          f"| yields {len(S['yields'])} releases {len(S['releases'])} | actions {u['actions']}", flush=True)
    for k in (*small.values(), ur, bg):
        k.finalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "run"])
    ap.add_argument("--policy", choices=["preempt", "drain", "wait", "kill", "partial", "slack"], default="preempt")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache"))
    ap.add_argument("--config", default="poisson", help="C3 preset name or config path")
    ap.add_argument("--urgent-rate", type=float, default=None, help="override: Poisson urgent rate (/s)")
    ap.add_argument("--deadline-ms", type=float, default=None, help="override: urgent TTFT deadline (ms)")
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-seq", type=int, default=512)
    ap.add_argument("--bg-prompt", type=int, default=32)
    ap.add_argument("--urgent-seq", type=int, default=80)
    ap.add_argument("--poll-us", type=float, default=100)
    ap.add_argument("--partial-workers", type=lambda x: [int(v) for v in x.split(",") if v], default=[])
    ap.add_argument("--costs", default=os.path.join(REPO, "part_d", "d3_policy", "costs_1.7b_measured.json"))
    ap.add_argument("--margin-ms", type=float, default=2.0)
    ap.add_argument("--risk", type=float, default=0.1)
    ap.add_argument("--out", default="results/e2e/run.json")
    a = ap.parse_args()
    {"compile": cmd_compile, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
