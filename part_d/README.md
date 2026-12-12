# D1: precompiled urgent path

A small-batch MPK kernel for urgent requests is compiled ahead of time and loaded next to the background kernel in the same process. The two kernels share weights and keep separate KV caches. When an urgent request arrives, the background kernel yields, the urgent kernel runs on the whole GPU, and then the background kernel resumes.

Needs the patched MPK (`mpk/setup_mpk.sh`, or set `MPK_A3`), the `mirage` conda env with CUDA 12.8, and Qwen3-1.7B in the Hugging Face cache.

```bash
cd part_d && mkdir -p results
sbatch env/job_d1.sbatch            # compile and run checks T0-T6
sbatch env/job_rate.sbatch          # urgent output divergence, alone vs after a yield
python tests/run_d1_fake.py         # CPU test against a fake MPK
```

Things to know:

- Call `set_prompts()` before every launch. Without it, every launch after the first generates no tokens.
- Worker counts in `--k-list` must divide the LM head into 64-row pieces (for example 16, 32, 48 or 96). Other counts crash with "misaligned address".
- The batch-1 urgent kernel flips a near-tie token in about 2% of runs, with or without a yield, so compare urgent outputs by rate, not exactly.
