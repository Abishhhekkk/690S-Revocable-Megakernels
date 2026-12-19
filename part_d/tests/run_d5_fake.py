import contextlib
import functools
import json
import os
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
os.environ["MIRAGE_HOME"] = os.path.join(HERE, "fake_mpk")
os.environ.setdefault("FAKE_MPK_STEP_S", "0.001")
os.environ["MPK_YIELD_MODE"] = "task"

import torch


def _cpu(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return fn(*a, **k)
    return w


for _n in ("zeros", "ones", "empty", "full", "arange", "tensor", "randn"):
    setattr(torch, _n, _cpu(getattr(torch, _n)))
_props = types.SimpleNamespace(major=8, minor=0, multi_processor_count=108, name="FAKE-A100")
torch.cuda.set_device = lambda *a: None
torch.cuda.synchronize = lambda *a: None
torch.cuda.mem_get_info = lambda *a: (30 * 2**30, 40 * 2**30)
torch.cuda.memory_allocated = lambda *a: 0
torch.cuda.memory_reserved = lambda *a: 0
torch.cuda.get_device_name = lambda *a: "FAKE-A100 (CPU test)"
torch.cuda.get_device_properties = lambda *a: _props
torch.device = lambda *a, **k: contextlib.nullcontext()

CUR = [None]


class Stream:
    def synchronize(self):
        pass


@contextlib.contextmanager
def stream(s):
    old, CUR[0] = CUR[0], s
    try:
        yield
    finally:
        CUR[0] = old


class Event:
    def record(self, s=None):
        s = s if s is not None else CUR[0]
        self.threads = [k._thread for k in KERNELS if k._running and k._stream is s and k._thread]

    def query(self):
        return not any(t.is_alive() for t in self.threads)

    def synchronize(self):
        for t in self.threads:
            t.join()


torch.cuda.Stream, torch.cuda.stream, torch.cuda.Event = Stream, stream, Event
torch.cuda.current_stream = lambda *a: types.SimpleNamespace(synchronize=lambda: None)

sys.path.insert(0, os.path.join(HERE, "fake_mpk", "python"))
import mirage

PK = mirage.PersistentKernel
STEP_S = float(os.environ["FAKE_MPK_STEP_S"])
KERNELS, THREADS = [], {}
LOG = dict(partial=0, max_released=0)


def released(k):
    return getattr(k, "_released", 0)


def others_released_enough(self):
    others = [k for k in KERNELS if k is not self and k._running]
    return others and all(released(k) >= self.num_workers + self.num_schedulers // 4 for k in others)


_init, _start, _decode, _reset = PK.__init__, PK._start, PK._decode, PK.init_request_func


def init(self, *a, **k):
    _init(self, *a, **k)
    KERNELS.append(self)


def start(self):
    self._released, self._stream = 0, CUR[0]
    if others_released_enough(self):
        with mirage._lock:
            mirage._running.add(id(self))
        self._stop.clear()
        self._running, self._ckpt = True, False
        self._thread = threading.Thread(target=self._decode, daemon=True)
        self._thread.start()
        return
    _start(self)


def decode(self):
    THREADS[threading.current_thread()] = self
    try:
        _decode(self)
    finally:
        THREADS.pop(threading.current_thread(), None)


def reset(self):
    if others_released_enough(self):
        self.meta["step"].zero_()
        self._served = False
        return
    _reset(self)


def partial_yield(self, ids):
    if not self._running:
        raise RuntimeError("persistent kernel is not running")
    assert len(ids) <= self.num_schedulers, "release beyond one worker per scheduler"
    t0 = time.perf_counter()
    time.sleep(0.001)
    self._released = len(ids)
    LOG["partial"] += 1
    LOG["max_released"] = max(LOG["max_released"], len(ids))
    return time.perf_counter() - t0


_sleep = time.sleep


def scaled_sleep(t):
    k = THREADS.get(threading.current_thread())
    if k is not None and t == STEP_S and released(k):
        t = t * k.num_workers / (k.num_workers - released(k))
    _sleep(t)


mirage.time.sleep = scaled_sleep
PK.__init__, PK._start, PK._decode, PK.init_request_func = init, start, decode, reset
PK.partial_yield = partial_yield

sys.path.insert(0, os.path.join(REPO, "e2e"))
import run_e2e


def run(policy, tmp, extra=(), tag=None):
    out = os.path.join(tmp, f"{tag or policy}.json")
    sys.argv = ["run_e2e.py", "run", "--policy", policy, "--cache", os.path.join(tmp, "cache"),
                "--bg-batch", "2", "--bg-seq", "96", "--bg-prompt", "16", "--urgent-seq", "40",
                "--duration", "3", "--poll-us", "200", "--out", out,
                *([] if "bursty" in extra else ["--urgent-rate", "4"]), *extra]
    run_e2e.main()
    return json.load(open(out))


def main():
    tmp = tempfile.mkdtemp(prefix="d5fake_")
    common = ["--cache", os.path.join(tmp, "cache"), "--bg-batch", "2", "--bg-seq", "96", "--bg-prompt", "16",
              "--urgent-seq", "40", "--partial-workers", "16,32"]
    sys.argv = ["run_e2e.py", "compile", *common]
    run_e2e.main()
    pw = ["--partial-workers", "16,32"]
    R = {p: run(p, tmp, pw if p in ("partial", "slack") else ()) for p in ("preempt", "wait", "partial", "slack")}
    bur = run("slack", tmp, ["--partial-workers", "16,32", "--config", "bursty", "--deadline-ms", "30",
                             "--duration", "12", "--seed", "2"],
              tag="slack_bursty")
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"{'ok  ' if cond else 'FAIL'} {name}")
        ok &= bool(cond)

    check("no illegal concurrent launch", not mirage.VIOLATIONS)
    for p, r in R.items():
        u = r["urgent"]
        check(f"{p}: every urgent request served", u["served"] == u["arrived"] > 0)
        check(f"{p}: ttft <= latency for every request",
              all(q["ttft_ms"] <= q["latency_ms"] + 1e-6 for q in r["requests"]))
        check(f"{p}: ttft before completion for some request",
              any(q["ttft_ms"] < q["latency_ms"] - 1 for q in r["requests"]))
        check(f"{p}: deadline met computed", u["deadline_met"] is not None)
        check(f"{p}: background batches identical", r["bg"]["batches_identical"] == r["bg"]["batches_done"] > 0)
    check("preempt yields, no releases", R["preempt"]["yields"]["n"] > 0 and R["preempt"]["releases"]["n"] == 0)
    check("wait yields only to end the run", R["wait"]["yields"]["n"] <= 1 and set(R["wait"]["urgent"]["actions"]) <= {"wait", "idle"})
    check("partial releases SMs and serves on the partial kernel",
          R["partial"]["releases"]["n"] > 0 and "partial32" in R["partial"]["urgent"]["actions"])
    check("partial release stays within one worker per scheduler", LOG["max_released"] <= 48)
    check("slack actions are valid", set(R["slack"]["urgent"]["actions"]) <= {"full", "partial16", "partial32", "wait", "idle"})
    check("slack records the cost table", R["slack"]["costs"] is not None)
    check("deadline override applied", all(q["deadline_ms"] == 30 for q in bur["requests"]))
    check("bursty arrivals used", bur["config"] == "bursty" and bur["urgent"]["served"] == bur["urgent"]["arrived"] > 0)
    sys.path.insert(0, os.path.join(HERE, "..", "d5_eval"))
    import analyze
    rows = analyze.summarize(analyze.load(tmp))
    check("analysis has one row per setting", len(rows) == 5 and os.path.exists(os.path.join(tmp, "summary.csv")) is False)
    sys.argv = ["analyze.py", tmp]
    analyze.main()
    check("analysis wrote summary.csv", os.path.exists(os.path.join(tmp, "summary.csv")))
    for p, r in R.items():
        print(f"{p:8s} actions {r['urgent']['actions']} met {r['urgent']['deadline_met']:.2f} "
              f"ttft p50 {r['urgent']['ttft_ms_p50']:.1f} ms bg {r['bg']['tokens_per_s']:.0f} tok/s")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
