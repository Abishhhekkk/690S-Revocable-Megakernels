"""Compare how often the urgent output diverges with and without a preceding yield.

    python d1_urgent/divergence_rate.py --cache kernel_cache --runs 200

Conditions, alternated in blocks so clock/thermal drift affects both equally:
  ALONE  urgent kernel with nothing else running
  YIELD  background launched, yielded at a random point, urgent runs, background resumes
Reference = most common urgent output. Per run: match or first differing token.
Reports both rates and a one-sided Fisher exact test (YIELD worse than ALONE).
"""
import argparse
import collections
import json
import os
import random
import sys
import time
from math import comb

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.mpk_runner import KernelCfg, MPKKernel, allocate_kv_cache, kernel_dir, load_shared  # noqa: E402

BG_PROMPT = "."
URGENT_PROMPT = "The capital of France is"


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def fisher_one_sided(a, n1, b, n2):
    """P(condition 2 has >= b divergences | totals), i.e. is condition 2 worse?"""
    K, N = a + b, n1 + n2
    return sum(comb(n2, k) * comb(n1, K - k) / comb(N, K) for k in range(b, min(K, n2) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default="kernel_cache")
    ap.add_argument("--runs", type=int, default=200, help="urgent runs PER condition")
    ap.add_argument("--block", type=int, default=20, help="runs per block before switching")
    ap.add_argument("--yields-per-bg", type=int, default=4)
    ap.add_argument("--gap-ms", type=float, nargs=2, default=[50, 400])
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-seq", type=int, default=512)
    ap.add_argument("--urgent-seq", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/d1_divergence_rate.json")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    bg_cfg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur_cfg = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    shared = load_shared(a.model, bg_cfg)
    _, ur_kv = allocate_kv_cache(shared, ur_cfg)
    ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
    bg = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    tok = shared.tokenizer

    def urgent():
        ur.set_prompts([URGENT_PROMPT])
        ur.run()
        return ur.outputs()[0]

    # background reference: one uninterrupted run
    bg.set_prompts([BG_PROMPT]); bg.run()
    bg_ref = bg.outputs()

    runs = {"ALONE": [], "YIELD": []}
    bg_runs = []

    def do_alone(n):
        for _ in range(n):
            runs["ALONE"].append(urgent())

    def do_yield(n):
        done = 0
        while done < n:
            bg.set_prompts([BG_PROMPT])
            ur.set_prompts([URGENT_PROMPT])          # prepared while GPU is free
            bg.launch()
            k = 0
            while k < a.yields_per_bg and done < n:
                time.sleep(rng.uniform(*a.gap_ms) / 1000)
                yielded, _ = bg.yield_now()
                if not yielded:
                    break
                ur.run()
                runs["YIELD"].append(ur.outputs()[0])
                ur.set_prompts([URGENT_PROMPT])
                bg.resume()
                k += 1
                done += 1
            bg.wait()
            bg_runs.append(bg.outputs() == bg_ref)

    t0 = time.time()
    while len(runs["ALONE"]) < a.runs or len(runs["YIELD"]) < a.runs:
        do_alone(min(a.block, a.runs - len(runs["ALONE"])))
        do_yield(min(a.block, a.runs - len(runs["YIELD"])))
        print(f"  progress: alone {len(runs['ALONE'])}/{a.runs}, yield {len(runs['YIELD'])}/{a.runs} "
              f"({time.time() - t0:.0f} s)", flush=True)

    # reference = most common urgent output over everything
    counts = collections.Counter(json.dumps(o) for o in runs["ALONE"] + runs["YIELD"])
    ref = json.loads(counts.most_common(1)[0][0])
    print(f"\nreference (most common output, seen {counts.most_common(1)[0][1]} times): "
          f"{tok.decode(ref, skip_special_tokens=True)[:70]!r}")
    print(f"distinct urgent outputs overall: {len(counts)}")

    R = dict(config=vars(a), distinct_outputs=len(counts), reference=ref,
             bg_identical_runs=sum(bg_runs), bg_total_runs=len(bg_runs), conditions={})
    for cond, outs in runs.items():
        pos = [first_diff(o, ref) for o in outs]
        bad = [p for p in pos if p is not None]
        R["conditions"][cond] = dict(runs=len(outs), diverged=len(bad),
                                     rate=len(bad) / len(outs),
                                     first_diff_positions=sorted(collections.Counter(bad).items()))
        print(f"{cond:6s} {len(bad):3d}/{len(outs)} diverged ({100*len(bad)/len(outs):.1f}%)   "
              f"first-diff token positions (position: count): {sorted(collections.Counter(bad).items())}")
    A, Y = R["conditions"]["ALONE"], R["conditions"]["YIELD"]
    p = fisher_one_sided(A["diverged"], A["runs"], Y["diverged"], Y["runs"])
    R["fisher_p_yield_worse"] = p
    print(f"\nIs YIELD worse than ALONE?  one-sided Fisher exact p = {p:.4f} "
          f"({'yes, significant' if p < 0.05 else 'no significant difference'} at 0.05)")
    print(f"background identical after yields: {sum(bg_runs)}/{len(bg_runs)} runs")
    ur.finalize(); bg.finalize()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
