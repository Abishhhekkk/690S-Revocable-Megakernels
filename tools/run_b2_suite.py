#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "checker.py")

CLEAN = [
    ("partial", []),
    ("full_during_partial", []),
    ("helper_then_full", []),
    ("race_full", []),
    ("over_release", []),
    ("full_yield", []),
    ("full_yield", ["--pause-ms", "6000"]),
    ("repeated_yield", ["--yields", "4", "--chains", "16", "--layers", "80"]),
]

FAULTS = [
    ("lost_task", "full_yield", [], True),
    ("stale_counter", "full_yield", [], True),
    ("early_task", "full_yield", [], "checker"),
    ("dup_exec", "full_yield", [], True),
    ("helper_slot0", "partial", [], True),
    ("dup_enqueue", "full_yield", [], False),
]


def run(cmd, cwd, timeout):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or "") + "\n[suite] TIMEOUT"


def one(exe, mode, extra, prefix, outdir, timeout=120):
    rc, out = run([exe, "--mode", mode, "--prefix", prefix] + extra, outdir, timeout)
    with open(os.path.join(outdir, prefix + ".stdout.txt"), "w") as f:
        f.write(out)
    prog_pass = rc == 0 and ("PASS: partial yield test" in out)
    crashed = ("FAIL: partial yield test" not in out) and ("PASS: partial yield test" not in out)
    log, graph = prefix + "_log.bin", prefix + "_graph.json"
    if crashed or not os.path.exists(os.path.join(outdir, log)):
        return prog_pass, None, crashed, out
    rc2, cout = run([sys.executable, "-I", CHECKER, log, graph], outdir, 60)
    with open(os.path.join(outdir, prefix + ".checker.txt"), "w") as f:
        f.write(cout)
    return prog_pass, rc2 == 0, crashed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, help="build directory with the two executables")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    build = os.path.abspath(a.build)
    out = os.path.abspath(a.out or os.path.join(build, "b2_runs"))
    os.makedirs(out, exist_ok=True)
    normal = os.path.join(build, "toy_partial_yield")
    b2 = os.path.join(build, "toy_partial_yield_b2")
    if os.name == "nt":
        normal += ".exe"
        b2 += ".exe"
    for e in (normal, b2):
        if not os.path.exists(e):
            sys.exit(f"missing executable {e} (build with -DENABLE_TASK_LOG=ON; with the "
                     f"Visual Studio generator use --build build\\Release)")

    results = []

    print("== CLEAN runs: checker and program must both PASS ==")
    for mode, extra in CLEAN:
        for r in range(a.repeat):
            label = f"{mode}#{r}"
            pp, cp, crashed, text = one(normal, mode, extra, f"clean_{mode}_{r}", out)
            ok = bool(pp and cp)
            detail = f"program={'PASS' if pp else 'FAIL'} checker={'PASS' if cp else ('FAIL' if cp is False else 'n/a')}"
            if crashed:
                detail += " (crashed/no verdict, see stdout file)"
            print(f"  {'ok  ' if ok else 'BAD '} {label:28s} {detail}")
            results.append((label, "clean", ok, detail))

    print("\n== FAULT runs: planted bugs must be caught by program AND checker ==")
    for name, mode, extra, must_catch in FAULTS:
        for r in range(a.repeat):
            label = f"{name}#{r}"
            pp, cp, crashed, text = one(b2, mode, ["--inject", name] + extra,
                                        f"fault_{name}_{r}", out)
            if crashed:
                ok = False
                detail = "crashed / no verdict (not a detection), see stdout file"
            elif must_catch == "checker":
                ok = cp is False
                detail = (f"checker={'caught' if cp is False else 'MISSED'} "
                          f"(program={'caught' if not pp else 'did not flag, fine'})")
            elif must_catch:
                ok = (not pp) and (cp is False)
                detail = (f"program={'caught' if not pp else 'MISSED'} "
                          f"checker={'caught' if cp is False else 'MISSED'}")
            else:
                ok = pp and cp
                detail = (f"tolerated fault: program={'PASS' if pp else 'FALSE POSITIVE'} "
                          f"checker={'PASS' if cp else 'FALSE POSITIVE'}")
            print(f"  {'ok  ' if ok else 'BAD '} {label:28s} {detail}")
            results.append((label, "fault" if must_catch else "tolerated", ok, detail))

    bad = [r for r in results if not r[2]]
    print(f"\n{len(results) - len(bad)}/{len(results)} expectations held")
    if bad:
        print("FAILED:", ", ".join(r[0] for r in bad))
    print("B2 SUITE", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
