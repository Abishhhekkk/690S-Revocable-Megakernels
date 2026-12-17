import argparse
import json
import multiprocessing as mp
import os
import queue
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "part_d"))
sys.path.insert(0, os.path.join(REPO, "e2e"))


def setup_env():
    if os.environ.get("D4_FAKE"):
        sys.path.insert(0, os.path.join(REPO, "part_d", "tests"))
        import run_d1_fake
        import contextlib
        import types
        import torch
        torch.cuda.Stream = lambda *x, **k: types.SimpleNamespace(cuda_stream=0, synchronize=lambda: None)
        torch.cuda.stream = lambda s: contextlib.nullcontext()


setup_env()
import torch
from common.mpk_runner import (KernelCfg, MPKKernel, allocate_kv_cache,
                               check_patched_mpk, kernel_dir, load_shared)
from partial_yield import prompt_ids, stage


def cfgs(a):
    bg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    return bg, ur


def rows(tok, a):
    return ([prompt_ids(tok, a.bg_prompt, 100 + r) for r in range(a.bg_batch)],
            [prompt_ids(tok, a.urgent_prompt, 7)])


def tokens_so_far(k):
    st, pl = k.step.cpu(), k.prompt_lengths.cpu()
    return int((st - pl).clamp(min=0).sum())


_BG_STREAM = []


def bg_stream():
    if not _BG_STREAM:
        _BG_STREAM.append(torch.cuda.Stream())
    return _BG_STREAM[0]


def launch_bg(k):
    with torch.cuda.stream(bg_stream()):
        k.launch()


def resume_bg(k):
    with torch.cuda.stream(bg_stream()):
        k.resume()


_UR_STREAM = []


def launch_ur(k):
    if not _UR_STREAM:
        _UR_STREAM.append(torch.cuda.Stream())
    with torch.cuda.stream(_UR_STREAM[0]):
        k.launch()


def wait_done(k, timeout_s):
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        if tokens_so_far(k) >= final_tokens(k):
            k.wait()
            return True
        time.sleep(0.0005)
    return False


def die_with_parent():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)
    except Exception:
        pass


def final_tokens(k):
    return sum(k.expected_tokens()) - k.cfg.batch


def run_once(k, r):
    stage(k, r)
    t0 = time.perf_counter()
    k.launch()
    k.wait()
    return (time.perf_counter() - t0) * 1000, k.outputs()


def summarize(name, R, trials, extra):
    lats = [t["urgent_latency_ms"] for t in trials if "urgent_latency_ms" in t]
    S = dict(mode=name, bg_alone_ms=R.get("bg_alone_ms"), bg_alone_tok_s=R.get("bg_alone_tok_s"),
             urgent_alone_ms=R.get("urgent_alone_ms"),
             urgent_ms_median=statistics.median(lats) if lats else None,
             urgent_ms_max=max(lats) if lats else None)
    S.update(extra)
    R["summary"] = S
    print("RESULT " + json.dumps(S), flush=True)


def save(a, R):
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(R, f, indent=1)


def cmd_compile(a):
    check_patched_mpk()
    bg, ur = cfgs(a)
    shared = load_shared(a.model, bg)
    for cfg in (bg, ur):
        out = kernel_dir(a.cache, cfg, a.model)
        if os.path.exists(os.path.join(out, "COMPILED_OK")):
            print(f"{cfg.name}: cached in {out}")
            continue
        kv = None if cfg.name == "background" else allocate_kv_cache(shared, cfg)[1]
        k = MPKKernel(shared, cfg, kv).compile(out)
        print(f"{cfg.name}: compiled in {k.timings['compile_s']:.0f} s -> {out}", flush=True)
        k.finalize()
        open(os.path.join(out, "COMPILED_OK"), "w").close()


class InProcess:

    def __init__(self, a):
        self.a = a
        self.bg_cfg, self.ur_cfg = cfgs(a)
        self.shared = load_shared(a.model, self.bg_cfg)
        self.bgk = self.load_bg()
        self.urk = MPKKernel(self.shared, self.ur_cfg, allocate_kv_cache(self.shared, self.ur_cfg)[1]).load(
            kernel_dir(a.cache, self.ur_cfg, a.model))
        self.bg_rows, self.ur_rows = rows(self.shared.tokenizer, a)
        self.used_gb = []

    def load_bg(self):
        return MPKKernel(self.shared, self.bg_cfg).load(kernel_dir(self.a.cache, self.bg_cfg, self.a.model))

    def references(self, R):
        run_once(self.bgk, self.bg_rows), run_once(self.urk, self.ur_rows)
        bgr = [run_once(self.bgk, self.bg_rows) for _ in range(self.a.ref_runs)]
        urr = [run_once(self.urk, self.ur_rows) for _ in range(3)]
        self.bg_ref, self.ur_ref = bgr[0][1], urr[0][1]
        self.det_rows = [r for r in range(self.bg_cfg.batch) if all(o[r] == self.bg_ref[r] for _, o in bgr)]
        self.bg_ms = statistics.median(t for t, _ in bgr)
        R.update(bg_alone_ms=self.bg_ms,
                 bg_alone_tok_s=sum(len(o) for o in self.bg_ref) / self.bg_ms * 1000,
                 urgent_alone_ms=statistics.median(t for t, _ in urr), det_rows=self.det_rows)
        print(f"background alone: {self.bg_ms:.0f} ms, {R['bg_alone_tok_s']:.0f} tok/s | "
              f"urgent alone: {R['urgent_alone_ms']:.1f} ms", flush=True)

    def bg_identical(self):
        out = self.bgk.outputs()
        return all(out[r] == self.bg_ref[r] for r in self.det_rows)

    def kill(self):
        t0 = time.perf_counter()
        stopped, _ = self.bgk.yield_now()
        t_stop = time.perf_counter()
        if not stopped:
            return False, (t_stop - t0) * 1000, 0.0
        self.bgk.finalize()
        self.bgk = self.load_bg()
        free, total = torch.cuda.mem_get_info()
        self.used_gb.append((total - free) / 2 ** 30)
        return True, (t_stop - t0) * 1000, (time.perf_counter() - t_stop) * 1000

    def urgent(self):
        stage(self.urk, self.ur_rows)
        self.urk.launch()
        self.urk.wait()
        return self.urk.outputs() == self.ur_ref


def child(a, extra):
    keys = ["model", "cache", "bg_batch", "bg_seq", "bg_prompt", "urgent_seq", "urgent_prompt", "ref_runs",
            "seed", "storm_cap", "max_restarts", "poll_s"]
    args = []
    for k in keys:
        args += ["--" + k.replace("_", "-"), str(getattr(a, k))]
    fd, out = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    proc = subprocess.run([sys.executable, os.path.abspath(__file__), a.cmd, "--one", "--out", out]
                          + args + extra, capture_output=True, text=True)
    rc = proc.returncode
    for line in (proc.stdout + proc.stderr).splitlines():
        if not line.startswith("RESULT"):
            print(line, flush=True)
    try:
        with open(out) as f:
            R = json.load(f)
    except (OSError, ValueError):
        R = None
    os.remove(out)
    if rc != 0 or R is None:
        print(f"[{a.cmd}] child {extra} failed with status {rc}", flush=True)
        return None
    return R


def cmd_kill(a):
    if not a.one:
        R = dict(args=vars(a), mode="kill")
        trials, used = [], []
        for t in range(a.trials):
            C = child(a, ["--trial", str(t)])
            if C is None:
                continue
            for k in ("bg_alone_ms", "bg_alone_tok_s", "urgent_alone_ms"):
                R.setdefault(k, C[k])
            trials += C["trials"]
            used += C.get("device_used_gb_after_reloads", [])
        R["trials"] = trials
        done = [t for t in trials if "urgent_latency_ms" in t]
        med = lambda xs: statistics.median(xs) if xs else None
        summarize("kill", R, done, dict(
            trials=len(trials), skipped=len(trials) - len(done),
            stop_ms_median=med([t["stop_ms"] for t in done]),
            lost_ms_median=med([t["lost_ms"] for t in done]),
            bg_slowdown_median=med([t["bg_slowdown"] for t in done]),
            bg_tok_s_during_urgent_median=0.0,
            bg_identical=f"{sum(t['bg_identical'] for t in done)}/{len(done)}",
            urgent_identical=f"{sum(t['urgent_identical'] for t in done)}/{len(done)}",
            device_used_gb_after_reload=used))
        save(a, R)
        return
    check_patched_mpk()
    P = InProcess(a)
    R = dict(args=vars(a), mode="kill")
    P.references(R)
    rng = random.Random(a.seed * 1000 + a.trial)
    trials = []
    for t in [a.trial]:
        stage(P.bgk, P.bg_rows)
        t_launch = time.perf_counter()
        launch_bg(P.bgk)
        time.sleep(rng.uniform(0.05, 0.6) * P.bg_ms / 1000)
        t_arr = time.perf_counter()
        lost_tok = tokens_so_far(P.bgk)
        killed, stop_ms, reload_ms = P.kill()
        if not killed:
            P.bgk.wait()
            trials.append(dict(skipped="background finished before the arrival"))
            continue
        ur_ok = P.urgent()
        t_ur = time.perf_counter()
        stage(P.bgk, P.bg_rows)
        t_restart = time.perf_counter()
        launch_bg(P.bgk)
        P.bgk.wait()
        t_bg = time.perf_counter()
        rec = dict(arrival_ms=(t_arr - t_launch) * 1000, stop_ms=stop_ms, reload_ms_excluded=reload_ms,
                   urgent_latency_ms=(t_ur - t_arr) * 1000 - reload_ms,
                   lost_tokens=lost_tok, lost_ms=(t_arr - t_launch) * 1000,
                   bg_completion_ms=(t_bg - t_launch) * 1000 - reload_ms,
                   bg_tok_s_during_urgent=0.0, urgent_identical=ur_ok, bg_identical=P.bg_identical())
        rec["bg_slowdown"] = rec["bg_completion_ms"] / P.bg_ms
        trials.append(rec)
        print(f"[kill] trial {t}: urgent {rec['urgent_latency_ms']:.1f} ms, lost {lost_tok} tokens "
              f"({rec['lost_ms']:.0f} ms), background done after {rec['bg_completion_ms']:.0f} ms "
              f"({rec['bg_slowdown']:.2f}x alone) ok={rec['bg_identical']}/{ur_ok}", flush=True)
    R["trials"] = trials
    done = [t for t in trials if "urgent_latency_ms" in t]
    summarize("kill", R, done, dict(
        stop_ms_median=statistics.median(t["stop_ms"] for t in done) if done else None,
        lost_ms_median=statistics.median(t["lost_ms"] for t in done) if done else None,
        bg_slowdown_median=statistics.median(t["bg_slowdown"] for t in done) if done else None,
        bg_tok_s_during_urgent_median=0.0,
        bg_identical=f"{sum(t['bg_identical'] for t in done)}/{len(done)}",
        urgent_identical=f"{sum(t['urgent_identical'] for t in done)}/{len(done)}"))
    R["device_used_gb_after_reloads"] = [round(x, 2) for x in P.used_gb]
    save(a, R)
    P.urk.finalize()
    P.bgk.finalize()


def storm_once(P, policy, arrivals_ms, cap_ms, max_restarts):
    stage(P.bgk, P.bg_rows)
    t0 = time.perf_counter()
    launch_bg(P.bgk)
    excluded = 0.0
    restarts = 0
    i = 0
    while True:
        now = (time.perf_counter() - t0) * 1000 - excluded
        if now > cap_ms:
            P.kill()
            return dict(completed=False, completion_ms=None, restarts=restarts, urgent_served=i)
        if i < len(arrivals_ms) and now >= arrivals_ms[i]:
            if policy == "kill":
                killed, _, reload_ms = P.kill()
                excluded += reload_ms
                if killed:
                    P.urgent()
                    restarts += 1
                    if restarts >= max_restarts:
                        return dict(completed=False, completion_ms=None, restarts=restarts, urgent_served=i + 1,
                                    reason="restart cap")
                    stage(P.bgk, P.bg_rows)
                    launch_bg(P.bgk)
                else:
                    P.urgent()
                    return dict(completed=True, completion_ms=now, restarts=restarts, urgent_served=i + 1)
            else:
                yielded, _ = P.bgk.yield_now()
                P.urgent()
                if yielded:
                    resume_bg(P.bgk)
                else:
                    return dict(completed=True, completion_ms=now, restarts=0, urgent_served=i + 1)
            i += 1
            continue
        if tokens_so_far(P.bgk) >= final_tokens(P.bgk):
            P.bgk.wait()
            return dict(completed=True, completion_ms=(time.perf_counter() - t0) * 1000 - excluded,
                        restarts=restarts, urgent_served=i)
        time.sleep(0.0005)


def storm_arrivals(a, rate, cap):
    rng = random.Random(a.seed)
    arrivals, t = [], 0.0
    while t < cap:
        t += rng.expovariate(rate) * 1000
        arrivals.append(t)
    return arrivals


def cmd_storm(a):
    if a.one:
        check_patched_mpk()
        P = InProcess(a)
        R = dict(args=vars(a), mode="storm")
        P.references(R)
        cap = a.storm_cap * P.bg_ms
        res = storm_once(P, a.policy, storm_arrivals(a, a.rate, cap), cap, a.max_restarts)
        res["slowdown"] = res["completion_ms"] / P.bg_ms if res["completed"] else None
        R.update(result=res, cap_ms=cap, device_used_gb_after_reloads=[round(x, 2) for x in P.used_gb])
        save(a, R)
        P.urk.finalize()
        P.bgk.finalize()
        return
    R = dict(args=vars(a), mode="storm", rates=[])
    for rate in a.rates:
        row = dict(rate_per_s=rate, mean_gap_ms=1000 / rate)
        for policy in ("yield", "kill"):
            C = child(a, ["--rate", str(rate), "--policy", policy])
            if C is None:
                row[policy] = dict(completed=False, completion_ms=None, restarts=None, slowdown=None, reason="failed")
                continue
            for k in ("bg_alone_ms", "bg_alone_tok_s", "urgent_alone_ms"):
                R.setdefault(k, C[k])
            row[policy] = dict(C["result"], cap_ms=C["cap_ms"])
        R["rates"].append(row)
        fmt = lambda r: (f"done in {r['completion_ms']:.0f} ms ({r['slowdown']:.2f}x)" if r["completed"]
                         else f"NOT done ({r.get('reason', 'time cap')})")
        y, k = row["yield"], row["kill"]
        print(f"[storm] {rate:g} urgent/s (mean gap {1000 / rate:.0f} ms vs batch {R.get('bg_alone_ms', 0):.0f} ms): "
              f"yield {fmt(y)} | kill {fmt(k)}, {k.get('restarts')} restarts", flush=True)
    summarize("storm", R, [], dict(rows=[dict(rate=r["rate_per_s"], yield_slowdown=r["yield"].get("slowdown"),
                                              kill_slowdown=r["kill"].get("slowdown"),
                                              kill_restarts=r["kill"].get("restarts"),
                                              kill_reason=r["kill"].get("reason")) for r in R["rates"]]))
    save(a, R)


def bg_worker(a, cmd_q, evt_q, warm):
    die_with_parent()
    try:
        setup_env()
        bg_cfg, _ = cfgs(a)
        t0 = time.perf_counter()
        shared = load_shared(a.model, bg_cfg)
        bgk = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
        bg_rows, _ = rows(shared.tokenizer, a)
        if warm:
            run_once(bgk, bg_rows)
        evt_q.put(("ready", time.perf_counter() - t0))
        while True:
            cmd = cmd_q.get()
            if cmd[0] == "exit":
                break
            stage(bgk, bg_rows)
            samples = []
            t_launch = time.perf_counter()
            launch_bg(bgk)
            evt_q.put(("launched", t_launch))
            total = final_tokens(bgk)
            while True:
                n = tokens_so_far(bgk)
                samples.append((time.perf_counter(), n))
                if n >= total:
                    break
                time.sleep(cmd[1])
            bgk.wait()
            evt_q.put(("done", t_launch, time.perf_counter(), samples, bgk.outputs()))
        bgk.finalize()
    except Exception:
        import traceback
        evt_q.put(("error", traceback.format_exc()))


class Proc:

    def __init__(self, ctx, a, warm=True):
        self.cmd, self.evt = ctx.Queue(), ctx.Queue()
        self.p = ctx.Process(target=bg_worker, args=(a, self.cmd, self.evt, warm), daemon=True)
        self.t_spawn = time.perf_counter()
        self.p.start()

    def kill(self):
        os.kill(self.p.pid, signal.SIGKILL)
        self.p.join()

    def poll(self, kind):
        try:
            while True:
                e = self.evt.get_nowait()
                if e[0] == kind:
                    return e
        except queue.Empty:
            return None

    def get(self, kind, timeout=3600):
        while True:
            e = self.evt.get(timeout=timeout)
            if e[0] == "error":
                raise RuntimeError("background process failed:\n" + e[1])
            if e[0] == kind:
                return e


def tokens_between(samples, t_a, t_b):
    def at(t):
        n = 0
        for ts, v in samples:
            if ts > t:
                break
            n = v
        return n
    return at(t_b) - at(t_a)


def urgent_process_side(a):
    _, ur_cfg = cfgs(a)
    shared = load_shared(a.model, ur_cfg)
    urk = MPKKernel(shared, ur_cfg).load(kernel_dir(a.cache, ur_cfg, a.model))
    _, ur_rows = rows(shared.tokenizer, a)
    return urk, ur_rows


def cmd_timeslice(a):
    check_patched_mpk()
    ctx = mp.get_context("spawn")
    name = "timeslice" + ("_mps" if a.mps else "")
    bg = Proc(ctx, a)
    bg.get("ready")
    urk, ur_rows = urgent_process_side(a)
    urr = [run_once(urk, ur_rows) for _ in range(4)][1:]
    ur_ref = urr[0][1]
    bgr = []
    for _ in range(1 + a.ref_runs):
        bg.cmd.put(("go", a.poll_s))
        bgr.append(bg.get("done"))
    bgr = bgr[1:]
    bg_ref = bgr[0][4]
    det_rows = [r for r in range(a.bg_batch) if all(e[4][r] == bg_ref[r] for e in bgr)]
    bg_ms = statistics.median((e[2] - e[1]) * 1000 for e in bgr)
    R = dict(args=vars(a), mode=name, bg_alone_ms=bg_ms,
             bg_alone_tok_s=sum(len(o) for o in bg_ref) / bg_ms * 1000,
             urgent_alone_ms=statistics.median(t for t, _ in urr), det_rows=det_rows)
    print(f"[{name}] background alone: {bg_ms:.0f} ms | urgent alone: {R['urgent_alone_ms']:.1f} ms", flush=True)
    rng = random.Random(a.seed)
    trials = []
    bg_timeout = max(60.0, 20 * bg_ms / 1000)
    for t in range(a.trials):
        stage(urk, ur_rows)
        bg.cmd.put(("go", a.poll_s))
        _, t_launch = bg.get("launched", timeout=120)
        time.sleep(max(0.0, t_launch + rng.uniform(0.05, 0.6) * bg_ms / 1000 - time.perf_counter()))
        t_arr = time.perf_counter()
        launch_ur(urk)
        if not wait_done(urk, a.hang_s):
            bg_done = bg.poll("done") is not None
            bg.kill()
            after_kill = wait_done(urk, a.hang_s)
            rec = dict(trial=t, hang="urgent", arrival_ms=(t_arr - t_launch) * 1000,
                       bg_finished_before_kill=bg_done, urgent_finished_after_bg_killed=after_kill)
            trials.append(rec)
            print(f"[{name}] trial {t}: HANG urgent not done after {a.hang_s:.0f} s "
                  f"(background finished: {bg_done}); after killing background, urgent finished: {after_kill}",
                  flush=True)
            if not after_kill:
                print(f"[{name}] urgent kernel still stuck, stopping this mode", flush=True)
                break
            bg = Proc(ctx, a, warm=False)
            bg.get("ready")
            continue
        t_ur = time.perf_counter()
        try:
            _, _, t_bg, samples, out = bg.get("done", timeout=bg_timeout)
        except queue.Empty:
            bg.kill()
            trials.append(dict(trial=t, hang="background", arrival_ms=(t_arr - t_launch) * 1000,
                               urgent_latency_ms=(t_ur - t_arr) * 1000))
            print(f"[{name}] trial {t}: urgent {(t_ur - t_arr) * 1000:.1f} ms, HANG background not done "
                  f"after {bg_timeout:.0f} s", flush=True)
            bg = Proc(ctx, a, warm=False)
            bg.get("ready")
            continue
        rec = dict(trial=t, arrival_ms=(t_arr - t_launch) * 1000, urgent_latency_ms=(t_ur - t_arr) * 1000,
                   urgent_done_after_bg=t_ur >= t_bg, bg_remaining_ms=(t_bg - t_arr) * 1000,
                   bg_tok_s_during_urgent=tokens_between(samples, t_arr, t_ur) / max(t_ur - t_arr, 1e-9),
                   bg_completion_ms=(t_bg - t_launch) * 1000,
                   urgent_identical=urk.outputs() == ur_ref,
                   bg_identical=all(out[r] == bg_ref[r] for r in det_rows))
        trials.append(rec)
        print(f"[{name}] trial {t}: urgent {rec['urgent_latency_ms']:.1f} ms "
              f"(bg had {rec['bg_remaining_ms']:.0f} ms left), bg {rec['bg_tok_s_during_urgent']:.0f} tok/s "
              f"ok={rec['bg_identical']}/{rec['urgent_identical']}", flush=True)
    R["trials"] = trials
    full = [t for t in trials if "hang" not in t]
    med = lambda xs: statistics.median(xs) if xs else None
    summarize(name, R, [t for t in trials if "urgent_latency_ms" in t], dict(
        trials=len(trials), hangs=sum("hang" in t for t in trials),
        hangs_urgent=sum(t.get("hang") == "urgent" for t in trials),
        hangs_background=sum(t.get("hang") == "background" for t in trials),
        urgent_after_bg=f"{sum(t['urgent_done_after_bg'] for t in full)}/{len(full)}",
        bg_tok_s_during_urgent_median=med([t["bg_tok_s_during_urgent"] for t in full]),
        bg_slowdown_median=med([t["bg_completion_ms"] / bg_ms for t in full]),
        bg_identical=f"{sum(t['bg_identical'] for t in full)}/{len(full)}",
        urgent_identical=f"{sum(t['urgent_identical'] for t in full)}/{len(full)}"))
    save(a, R)
    if bg.p.is_alive():
        bg.cmd.put(("exit",))
        bg.p.join(timeout=120)
        if bg.p.is_alive():
            bg.kill()
    urk.finalize()


def cmd_killproc(a):
    check_patched_mpk()
    ctx = mp.get_context("spawn")
    urk, ur_rows = urgent_process_side(a)
    urr = [run_once(urk, ur_rows) for _ in range(4)][1:]
    ur_ref = urr[0][1]
    bg = Proc(ctx, a)
    _, first_ready_s = bg.get("ready")
    bg.cmd.put(("go", a.poll_s))
    e = bg.get("done")
    bg_ms = (e[2] - e[1]) * 1000
    R = dict(args=vars(a), mode="killproc", bg_alone_ms=bg_ms,
             bg_alone_tok_s=sum(len(o) for o in e[4]) / bg_ms * 1000,
             urgent_alone_ms=statistics.median(t for t, _ in urr), first_ready_s=first_ready_s)
    print(f"[killproc] background alone: {bg_ms:.0f} ms | urgent alone: {R['urgent_alone_ms']:.1f} ms | "
          f"process ready in {first_ready_s:.1f} s", flush=True)
    rng = random.Random(a.seed)
    trials = []
    for t in range(a.trials):
        stage(urk, ur_rows)
        bg.cmd.put(("go", a.poll_s))
        _, t_launch = bg.get("launched")
        time.sleep(max(0.0, t_launch + rng.uniform(0.05, 0.6) * bg_ms / 1000 - time.perf_counter()))
        t_arr = time.perf_counter()
        os.kill(bg.p.pid, signal.SIGKILL)
        bg.p.join()
        t_free = time.perf_counter()
        urk.launch()
        urk.wait()
        t_ur = time.perf_counter()
        ur_ok = urk.outputs() == ur_ref
        bg = Proc(ctx, a, warm=False)
        _, ready_s = bg.get("ready")
        t_ready = time.perf_counter()
        bg.cmd.put(("go", a.poll_s))
        _, l2, d2, _, _ = bg.get("done")
        rec = dict(arrival_ms=(t_arr - t_launch) * 1000, gpu_free_ms=(t_free - t_arr) * 1000,
                   urgent_latency_ms=(t_ur - t_arr) * 1000, restart_s=t_ready - t_ur,
                   restart_inside_process_s=ready_s, lost_ms=(t_arr - t_launch) * 1000,
                   bg_completion_ms=(t_arr - t_launch + t_ready - t_arr + d2 - l2) * 1000,
                   urgent_identical=ur_ok)
        rec["bg_slowdown"] = rec["bg_completion_ms"] / bg_ms
        trials.append(rec)
        print(f"[killproc] trial {t}: GPU free after {rec['gpu_free_ms']:.1f} ms, urgent "
              f"{rec['urgent_latency_ms']:.1f} ms, restart {rec['restart_s']:.1f} s, lost {rec['lost_ms']:.0f} ms, "
              f"background {rec['bg_slowdown']:.1f}x alone", flush=True)
    R["trials"] = trials
    summarize("killproc", R, trials, dict(
        gpu_free_ms_median=statistics.median(t["gpu_free_ms"] for t in trials),
        restart_s_median=statistics.median(t["restart_s"] for t in trials),
        lost_ms_median=statistics.median(t["lost_ms"] for t in trials),
        bg_slowdown_median=statistics.median(t["bg_slowdown"] for t in trials),
        bg_tok_s_during_urgent_median=0.0,
        urgent_identical=f"{sum(t['urgent_identical'] for t in trials)}/{len(trials)}"))
    save(a, R)
    bg.cmd.put(("exit",))
    bg.p.join(timeout=120)
    urk.finalize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["compile", "kill", "storm", "timeslice", "killproc"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cache", default=os.path.join(REPO, "results", "kernel_cache_py2"))
    p.add_argument("--bg-batch", type=int, default=8)
    p.add_argument("--bg-seq", type=int, default=512)
    p.add_argument("--bg-prompt", type=int, default=32)
    p.add_argument("--urgent-seq", type=int, default=80)
    p.add_argument("--urgent-prompt", type=int, default=24)
    p.add_argument("--ref-runs", type=int, default=3)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--rates", type=float, nargs="+", default=[0.25, 0.5, 1, 2])
    p.add_argument("--storm-cap", type=float, default=6.0, help="give up after this many x background-alone time")
    p.add_argument("--poll-s", type=float, default=0.001)
    p.add_argument("--hang-s", type=float, default=60.0, help="timeslice: urgent counts as hung after this")
    p.add_argument("--mps", action="store_true", help="label only: MPS daemon was started by the job")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-restarts", type=int, default=12, help="storm: kill-restart stops counting after this many")
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--trial", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--rate", type=float, default=1.0, help=argparse.SUPPRESS)
    p.add_argument("--policy", default="yield", help=argparse.SUPPRESS)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    {"compile": cmd_compile, "kill": cmd_kill, "storm": cmd_storm, "timeslice": cmd_timeslice,
     "killproc": cmd_killproc}[a.cmd](a)


if __name__ == "__main__":
    main()
