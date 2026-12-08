"""No-megakernel baseline: the same background and urgent workloads with plain HF
transformers (one kernel launch per op), greedy, decode to a fixed length like MPK.

  eager     DynamicCache, no compile (what most people run)
  compiled  StaticCache + torch.compile reduce-overhead (CUDA graphs): the strong baseline

Ordinary serving can preempt between decode steps for free, so its urgent latency with
step-level preemption is about one background step + the urgent request alone. We report
that bound next to the throughput the megakernel gives up.

    python e2e/hf_baseline.py --model Qwen/Qwen3-1.7B --bg-seq 512 --mode compiled --out x.json
"""
import argparse
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXT = ("Item {i}: the quick brown fox jumps over the lazy dog while the committee reviews "
        "the quarterly report on infrastructure spending. ")


def prompt_ids(tok, n, salt):  # same prompts as e2e/partial_yield.py
    return tok("".join(TEXT.format(i=salt * 1000 + i) for i in range(n // 8 + 4))).input_ids[:n]


def timed_generate(model, ids, new, static):
    kw = dict(cache_implementation="static") if static else {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                         max_new_tokens=new, min_new_tokens=new, pad_token_id=0, **kw)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000, out[:, ids.shape[1]:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--mode", choices=["eager", "compiled"], default="compiled")
    p.add_argument("--bg-batch", type=int, default=8)
    p.add_argument("--bg-seq", type=int, default=512)
    p.add_argument("--bg-prompt", type=int, default=32)
    p.add_argument("--urgent-seq", type=int, default=80)
    p.add_argument("--urgent-prompt", type=int, default=24)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", default="")
    a = p.parse_args()

    torch.cuda.set_device(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    static = a.mode == "compiled"
    bg = torch.tensor([prompt_ids(tok, a.bg_prompt, 100 + r) for r in range(a.bg_batch)], device="cuda")
    ur = torch.tensor([prompt_ids(tok, a.urgent_prompt, 7)], device="cuda")
    bg_new, ur_new = a.bg_seq - a.bg_prompt, a.urgent_seq - a.urgent_prompt

    R = dict(args=vars(a), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    with torch.inference_mode():
        for name, ids, new in (("bg", bg, bg_new), ("urgent", ur, ur_new)):
            t0 = time.perf_counter()
            for _ in range(2):                                   # warm-up / compile
                timed_generate(model, ids, new, static)
            R[f"{name}_warmup_s"] = time.perf_counter() - t0
            ms = [timed_generate(model, ids, new, static)[0] for _ in range(a.trials)]
            R[f"{name}_ms"] = ms
            R[f"{name}_ms_median"] = statistics.median(ms)
            print(f"[{a.mode}] {name}: {statistics.median(ms):.1f} ms median "
                  f"(warm-up {R[f'{name}_warmup_s']:.0f} s)", flush=True)

    bg_ms = R["bg_ms_median"]
    step_ms = bg_ms / bg_new
    S = dict(model=a.model, mode=a.mode, bg_batch=a.bg_batch, bg_seq=a.bg_seq,
             bg_tok_s=a.bg_batch * bg_new / bg_ms * 1000, bg_ms=bg_ms, bg_step_ms=step_ms,
             urgent_alone_ms=R["urgent_ms_median"],
             urgent_step_preempt_ms_bound=R["urgent_ms_median"] + step_ms)
    R["summary"] = S
    print("RESULT " + json.dumps(S), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
