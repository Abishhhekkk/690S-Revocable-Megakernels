"""Check whether background kernel state affects the urgent kernel's output.

    python d1_urgent/diagnose_t4b.py --cache kernel_cache

Uses the compiled kernels from urgent_path.py. Cases, each compared with urgent alone:
  R1  urgent alone, repeated                   -> baseline determinism
  R2  background alone, repeated
  R3  urgent right after a background run, repeated
  B   after a completed background run
  C   while the background kernel is yielded
  C2  after the background resumed and finished
  C3  urgent again with nothing in between
  B2  background again, then urgent
Also compares checksums of all shared tensors (weights, LM head, RoPE) before and after.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from common.mpk_runner import KernelCfg, MPKKernel, allocate_kv_cache, kernel_dir, load_shared  # noqa: E402

BG_PROMPT = "."
URGENT_PROMPT = "The capital of France is"


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def checksums(shared):
    """Cheap fingerprint of every shared tensor the kernels read."""
    out = {}
    for name, p in [("lm_head_padded", shared.lm_head_weight),
                    ("cos", shared.position_embeddings[0]), ("sin", shared.position_embeddings[1])]:
        out[name] = float(p.float().sum())
    for name, p in shared.model.named_parameters() if hasattr(shared.model, "named_parameters") else []:
        out[name] = float(p.float().sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default="kernel_cache")
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-seq", type=int, default=512)
    ap.add_argument("--urgent-seq", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=30, help="runs per repetition test")
    ap.add_argument("--out", default="results/d1_diagnose_t4b.json")
    a = ap.parse_args()

    bg_cfg = KernelCfg("background", batch=a.bg_batch, batch_tokens=max(a.bg_batch, 8), max_seq=a.bg_seq)
    ur_cfg = KernelCfg("urgent", batch=1, batch_tokens=8, max_seq=a.urgent_seq)
    shared = load_shared(a.model, bg_cfg)
    _, ur_kv = allocate_kv_cache(shared, ur_cfg)
    ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
    bg = MPKKernel(shared, bg_cfg).load(kernel_dir(a.cache, bg_cfg, a.model))
    tok = shared.tokenizer
    sums0 = checksums(shared)

    def urgent():
        ur.set_prompts([URGENT_PROMPT])
        ur.run()
        return ur.outputs()[0]

    R = {"cases": []}

    def record(case, out, ref):
        d = first_diff(out, ref)
        R["cases"].append(dict(case=case, same=d is None, first_diff=d, tokens=out,
                               text=tok.decode(out, skip_special_tokens=True)))
        print(f"{case:55s} same={d is None!s:5s} first_diff_at={d}   "
              f"{tok.decode(out, skip_special_tokens=True)[:70]!r}", flush=True)

    def bg_run():
        bg.set_prompts([BG_PROMPT])
        bg.run()
        return bg.outputs()

    def repetition(name, fn, n):
        """Run fn n times; count distinct outputs and where they first differ."""
        outs = [fn() for _ in range(n)]
        first = outs[0]
        distinct = {json.dumps(o) for o in outs}
        n_diff = sum(o != first for o in outs)
        pos = sorted({first_diff_tokens(o, first) for o in outs if o != first})
        R.setdefault("repetition", {})[name] = dict(runs=n, distinct_outputs=len(distinct),
                                                    runs_differing_from_first=n_diff,
                                                    first_diff_token_positions=pos)
        print(f"{name:55s} {n} runs -> {len(distinct)} distinct output(s); "
              f"{n_diff} differ from run 1; first differing token positions: {pos[:10]}", flush=True)
        return first

    def first_diff_tokens(o, ref):
        if isinstance(o[0], list):          # background: list of requests
            for r, (x, y) in enumerate(zip(o, ref)):
                d = first_diff(x, y)
                if d is not None:
                    return (r, d)
            return None
        return first_diff(o, ref)

    # R1: urgent alone
    print("=== repetition tests ===")
    ref = repetition("R1 urgent alone", urgent, a.repeats)
    # R2: background alone
    repetition("R2 background alone", bg_run, max(5, a.repeats // 3))
    # R3: urgent after background
    def urgent_after_bg():
        bg_run()
        return urgent()
    repetition("R3 urgent right after background", urgent_after_bg, max(5, a.repeats // 3))

    print("\n=== single cases vs R1's first output ===")
    # A: urgent alone x3
    print(f"{'reference (urgent alone #1)':55s} {tok.decode(ref, skip_special_tokens=True)[:70]!r}")
    for i in range(2):
        record(f"A{i+2} urgent alone again", urgent(), ref)

    # B: background finished, then urgent
    bg.set_prompts([BG_PROMPT]); bg.run()
    record("B  after background ran to completion", urgent(), ref)

    # C: background yielded (paused, resident), then urgent
    bg.set_prompts([BG_PROMPT]); bg.launch(); time.sleep(0.3)
    yielded, y_ms = bg.yield_now()
    record(f"C  while background is yielded (yielded={yielded})", urgent(), ref)
    if yielded:
        bg.resume(); bg.wait()
    record("C2 after that background resumed and finished", urgent(), ref)

    # C3: urgent again, nothing in between
    record("C3 urgent again (no background in between)", urgent(), ref)

    # shared tensors modified?
    sums1 = checksums(shared)
    changed = [k for k in sums0 if sums0[k] != sums1[k]]
    R["shared_tensors_changed"] = changed
    print(f"\nshared tensors whose checksum changed: {changed if changed else 'none'}")

    # B2: background again, then urgent
    bg.set_prompts([BG_PROMPT]); bg.run()
    out_b2 = urgent()
    record("B2 background again, then urgent", out_b2, ref)
    ur.finalize(); bg.finalize()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
