import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_d1_fake

sys.path.insert(0, os.path.join(HERE, "..", "d2_memory"))
import measure_fit


def main():
    tmp = tempfile.mkdtemp(prefix="d2fake_")
    common = ["--cache", os.path.join(tmp, "cache"), "--outdir", os.path.join(tmp, "out"),
              "--configs", "8,256,128", "16,256,128", "--variants", "16", "32",
              "--urgent-seq", "32"]
    try:
        sys.argv = ["measure_fit.py", "compile", "--inprocess"] + common
        measure_fit.main()
        sys.argv = ["measure_fit.py", "run", "--inprocess"] + common
        measure_fit.main()
        rows = json.load(open(os.path.join(tmp, "out", "summary.json")))
        ok = len(rows) == 2 and all(r.get("fits") and all(r["checks"].values()) for r in rows)
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
