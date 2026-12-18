import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "d3_policy"))
from policy import Costs
from simulate import generate, policies, simulate


def main():
    wl = os.environ.get("WORKLOAD_DIR", os.path.join(HERE, "..", "..", "workload"))
    c = Costs(os.path.join(HERE, "..", "d3_policy", "costs_1.7b.json"))
    ok = True
    for dt, dl in (("completion", 150.0), ("ttft", 50.0)):
        reqs = generate(wl, "poisson", 0, 120.0, 1.0, dl)
        res = {}
        for pol, again in zip(policies(c, dt, 2.0, 0.1), policies(c, dt, 2.0, 0.1)):
            r1 = simulate(c, pol, reqs, dt)
            r2 = simulate(c, again, reqs, dt)
            res[pol.name] = r1
            checks = {
                "all urgent served": r1["urgent"] == len(reqs),
                "background throughput in [0, 1]": 0.0 <= r1["bg_throughput"] <= 1.0 + 1e-9,
                "deterministic": (r1["deadline_met"], r1["bg_throughput"]) == (r2["deadline_met"], r2["bg_throughput"]),
            }
            for k, v in checks.items():
                if not v:
                    ok = False
                    print(f"FAIL {dt} {pol.name}: {k}")
        if res["slack"]["deadline_met"] < res["always-partial16"]["deadline_met"]:
            ok = False
            print(f"FAIL {dt}: slack meets fewer deadlines than always-partial16")
        if res["slack"]["bg_throughput"] < res["always-full"]["bg_throughput"] - 1e-9:
            ok = False
            print(f"FAIL {dt}: slack keeps less background throughput than always-full")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
