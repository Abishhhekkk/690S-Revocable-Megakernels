import argparse
import glob
import json
import math
import os


def load(path):
    with open(path) as f:
        return json.load(f)["summary"], json.load(open(path))["args"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", help="directory with e2e/partial_yield.py JSON outputs (py_w*_r*_p*.json)")
    ap.add_argument("--base", required=True, help="cost table to start from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = json.load(open(a.base))
    runs = []
    for f in sorted(glob.glob(os.path.join(a.results, "py_w*_r*_p*.json"))):
        S, A = load(f)
        runs.append((A["urgent_workers"], A["release"], A["urgent_prompt"], A["urgent_seq"], A["bg_seq"],
                     A["bg_prompt"], A["bg_batch"], S, os.path.basename(f)))
    if not runs:
        raise SystemExit("no partial_yield results found")
    chunk = C["urgent"]["prefill_tokens_per_step"]["value"]
    pts = []
    for w, r, p, seq, *_rest in runs:
        S = _rest[-2]
        steps = math.ceil(p / chunk) + (seq - p) - 1
        pts.append((steps, S["urgent_full_alone_ms"]))
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    var = sum((x - mx) ** 2 for x, _ in pts)
    step = sum((x - mx) * (y - my) for x, y in pts) / var if var > 0 else my / mx
    launch = max(0.0, my - step * mx) if var > 0 else C["urgent"]["launch_ms"]["value"]
    src = ", ".join(sorted({x[-1] for x in runs}))
    C["urgent"]["step_ms"] = {"value": round(step, 4), "source": f"fitted from urgent_full_alone_ms in {src}"}
    C["urgent"]["launch_ms"] = {"value": round(launch, 4), "source": "fitted intercept"}
    slow = {"96": 1.0}
    slow_alone = {"96": 1.0}
    frac, rel, rest = {}, [], []
    opts = []
    for w, r, p, seq, bg_seq, bg_prompt, bg_batch, S, name in runs:
        contended = S["P3_urgent_ms_median"] - S["P3_release_ms_median"] - S["P3_reset_ms_median"]
        slow.setdefault(str(w), []).append(contended / S["urgent_full_alone_ms"])
        slow_alone.setdefault(str(w), []).append(S["urgent_small_alone_ms"] / S["urgent_full_alone_ms"])
        frac.setdefault(str(r), []).append(S["P3_bg_tok_s_during_urgent_median"] / S["bg_alone_tok_s"])
        rel.append(S["P3_release_ms_median"])
        rest.append(S["P3_restore_ms_median"])
        if {"workers": w, "release": r} not in opts:
            opts.append({"workers": w, "release": r})
        C["background"]["tok_s"] = {"value": round(S["bg_alone_tok_s"], 2), "source": name}
        C["background"]["batch_ms"] = {"value": round(bg_batch * (bg_seq - bg_prompt) / S["bg_alone_tok_s"] * 1000, 1),
                                       "source": f"{bg_batch} x {bg_seq - bg_prompt} tokens at measured tok/s, {name}"}
    med = lambda xs: sorted(xs)[len(xs) // 2]
    for d in (slow, slow_alone, frac):
        for k, x in d.items():
            d[k] = round(med(x), 4) if isinstance(x, list) else x
    C["urgent"]["slowdown_by_workers"] = {"value": slow, "source": f"(P3_urgent_ms - release - reset) / urgent_full_alone_ms: urgent on the released SMs while background runs, {src}"}
    C["urgent"]["slowdown_alone_by_workers"] = {"value": slow_alone, "source": f"urgent_small_alone_ms / urgent_full_alone_ms, {src}"}
    C["partial_yield"]["options"] = {"value": opts, "source": src}
    C["partial_yield"]["bg_fraction_by_release"] = {"value": frac, "source": f"P3 bg tok/s during urgent / alone, {src}"}
    C["partial_yield"]["release_ms"] = {"value": round(med(rel), 4), "source": f"median P3_release_ms, {src}"}
    C["partial_yield"]["restore_ms"] = {"value": round(med(rest), 4), "source": f"median P3_restore_ms, {src}"}
    with open(a.out, "w") as f:
        json.dump(C, f, indent=2)
    print(f"wrote {a.out}: step {step:.3f} ms, launch {launch:.2f} ms, slowdown {slow}, bg fraction {frac}, "
          f"release {med(rel):.3f} ms, restore {med(rest):.3f} ms")


if __name__ == "__main__":
    main()
