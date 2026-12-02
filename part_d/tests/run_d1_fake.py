"""Run d1_urgent/urgent_path.py against the fake MPK (tests/fake_mpk) on a CPU.

    python tests/run_d1_fake.py              # expected: RESULT: PASS
    python tests/run_d1_fake.py A_shared_kv  # planted bug, expected: RESULT: FAIL

Tests control flow only (yield/resume order, output comparison, KV separation, no launch
while another kernel runs). Not performance, memory or real MPK behaviour.
"""
import functools
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
os.environ["MIRAGE_HOME"] = os.path.join(HERE, "fake_mpk")

import torch  # noqa: E402

# ---- make "cuda" mean "cpu" -------------------------------------------------------------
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
torch.cuda.current_stream = lambda *a: types.SimpleNamespace(synchronize=lambda: None)
torch.device = lambda *a, **k: __import__("contextlib").nullcontext()

sys.path.insert(0, os.path.join(ROOT, "d1_urgent"))
import urgent_path  # noqa: E402
import mirage  # noqa: E402  (the fake, via MIRAGE_HOME)
import json  # noqa: E402


MUTANTS = {
    # A: urgent kernel accidentally gets the BACKGROUND's KV cache
    "A_shared_kv": lambda: setattr(urgent_path, "allocate_kv_cache",
                                   lambda sh, cfg: (sh.model.model.kv_cache[0], sh.model.model.kv_cache)),
    # B: yield_now() reports success but never stops the background kernel
    "B_no_yield": lambda: setattr(urgent_path.MPKKernel, "yield_now", lambda self: (True, 0.0)),
    # C: resume() silently does nothing
    "C_no_resume": lambda: setattr(urgent_path.MPKKernel, "resume", lambda self: 0.0),
}


def main():
    mutant = sys.argv[1] if len(sys.argv) > 1 else None
    if mutant:
        print(f"*** planting bug {mutant} ***")
        MUTANTS[mutant]()
    tmp = tempfile.mkdtemp(prefix="d1fake_")
    cache, out_c, out_r = (os.path.join(tmp, x) for x in ("cache", "c.json", "r.json"))
    common = ["--cache", cache, "--bg-seq", "256", "--urgent-seq", "32", "--k-list", "16", "32"]
    run_extra = ["--t6-inprocess"]
    try:
        sys.argv = ["urgent_path.py", "compile", "--out", out_c] + common
        urgent_path.main()
        sys.argv = ["urgent_path.py", "run", "--out", out_r, "--trials", "3",
                    "--yields-per-trial", "3", "--gap-ms", "20", "120"] + common + run_extra
        urgent_path.main()
        R = json.load(open(out_r))
    except Exception as e:          # an MPK error from a planted bug counts as detected
        print(f"\nRESULT: FAIL (crashed: {type(e).__name__}: {e})")
        return 1
    try:
        print("\n================ fake-MPK D1 test ================")
        for k, v in R["checks"].items():
            print(f"  {k:24s} {'PASS' if v else 'FAIL'}")
        print(f"  yields performed         {sum(t['yields'] for t in R['trials'])}")
        print(f"  launch-while-running     {len(mirage.VIOLATIONS)} violations")
        ok = R["all_pass"] and not mirage.VIOLATIONS and sum(t["yields"] for t in R["trials"]) > 0
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
