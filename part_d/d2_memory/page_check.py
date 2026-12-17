import argparse
import collections
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.mpk_runner import KernelCfg, MPKKernel, allocate_kv_cache, kernel_dir, load_shared
from measure_fit import bg_cfg

PROMPT = "."


def first_diff(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def first_diff_batch(o, ref):
    for r, (x, y) in enumerate(zip(o, ref)):
        d = first_diff(x, y)
        if d is not None:
            return [r, d]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default="kernel_cache_d2")
    ap.add_argument("--configs", nargs="+", default=["8,1024,4096", "8,1024,128", "8,128,128", "1,1024,128"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="results/d2_page_check.json")
    a = ap.parse_args()

    tiny = KernelCfg("tiny", batch=1, batch_tokens=8, max_seq=128, page_size=128, min_pages=0)
    shared = load_shared(a.model, tiny)
    tok = shared.tokenizer
    R = {"configs": {}}
    ref0 = None
    for spec in a.configs:
        cfg = bg_cfg(spec)
        pool, kv = allocate_kv_cache(shared, cfg)
        k = MPKKernel(shared, cfg, kv).load(kernel_dir(a.cache, cfg, a.model))
        outs = []
        for _ in range(a.runs):
            k.set_prompts([PROMPT])
            k.run()
            outs.append(k.outputs())
        k.finalize()
        counts = collections.Counter(json.dumps(o) for o in outs)
        common = json.loads(counts.most_common(1)[0][0])
        diffs = [first_diff_batch(o, common) for o in outs if o != common]
        rows_agree = [all(r == o[0] for r in o) for o in outs]
        if ref0 is None:
            ref0 = common
        n = min(len(common[0]), len(ref0[0]))
        vs_ref = first_diff(common[0][:n], ref0[0][:n])
        pages_per_req = -(-cfg.max_seq // cfg.page_size)
        R["configs"][spec] = dict(name=cfg.name, pages_per_request=pages_per_req, pool_pages=cfg.pages(),
                                  distinct_outputs=len(counts), runs=len(outs),
                                  differing_runs_first_diff=diffs,
                                  runs_with_all_requests_identical=sum(rows_agree),
                                  first_diff_vs_first_config_req0=vs_ref,
                                  compared_tokens=n,
                                  text_req0=tok.decode(common[0][:60], skip_special_tokens=True))
        c = R["configs"][spec]
        print(f"\n=== {cfg.name}  ({pages_per_req} page(s) per request, pool {cfg.pages()} pages)")
        print(f"  distinct outputs over {len(outs)} runs: {len(counts)}   "
              f"first (request, token) of differing runs: {diffs[:8]}")
        print(f"  runs where all {cfg.batch} requests are identical: {sum(rows_agree)}/{len(outs)}")
        print(f"  vs {a.configs[0]} (request 0, first {n} tokens): first diff at {vs_ref}")
        print(f"  text: {c['text_req0'][:150]!r}", flush=True)
        del k, kv, pool
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
