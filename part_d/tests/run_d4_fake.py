import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "d4_baselines", "prior_work.py")


def run(args):
    env = dict(os.environ, D4_FAKE="1")
    p = subprocess.run([sys.executable, SCRIPT] + args, env=env, capture_output=True, text=True, timeout=900)
    return p.returncode, [l for l in p.stdout.splitlines() if l.startswith("RESULT")], p.stdout + p.stderr


def meaningful(mode, res):
    S = json.loads(res[0][len("RESULT "):])
    if mode == "kill":
        return S["urgent_ms_median"] is not None and S["bg_identical"] not in ("0/0",)
    if mode == "storm":
        return any(r["kill_restarts"] > 0 for r in S["rows"])
    if mode in ("timeslice", "killproc"):
        return S["urgent_ms_median"] is not None
    return True


def main():
    tmp = tempfile.mkdtemp(prefix="d4fake_")
    common = ["--cache", os.path.join(tmp, "c"), "--bg-seq", "128", "--urgent-seq", "32",
              "--bg-prompt", "8", "--urgent-prompt", "8", "--ref-runs", "2"]
    ok = run(["compile"] + common)[0] == 0
    for mode, extra in [("kill", ["--trials", "2"]), ("storm", ["--rates", "8", "--storm-cap", "3"]),
                        ("timeslice", ["--trials", "2"]), ("killproc", ["--trials", "1"])]:
        rc, res, log = run([mode] + common + extra)
        good = rc == 0 and len(res) == 1 and meaningful(mode, res)
        print(f"{mode:10s} {'ok' if good else 'FAILED'}")
        if not good:
            print(log[-2000:])
        ok &= good
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
