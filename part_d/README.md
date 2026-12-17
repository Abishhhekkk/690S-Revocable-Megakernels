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

# D2: memory fit on a 40 GB A100

`d2_memory/measure_fit.py` loads one background configuration together with the urgent kernel and the 16/32/48-worker urgent variants in a fresh process. It records device memory after each stage and checks that both kernels generate full output, that background output is deterministic, and that one yield cycle leaves background output unchanged. Each kernel is compiled in its own process, because a loaded MPK kernel keeps its device memory until the process exits.

```bash
cd part_d && mkdir -p results
sbatch --constraint=a100-40g env/job_d2.sbatch
EMULATE=39.39 sbatch env/job_d2.sbatch                             # 80 GB card, 40 GB visible
CONFIGS="8,4096,4096 32,4096,4096" OUTDIR=results/d2_final sbatch env/job_d2.sbatch
sbatch env/job_d2_pages.sbatch                                     # determinism vs KV pool size
python tests/run_d2_fake.py                                        # CPU test against a fake MPK
```

Configs are `batch,max_seq,page_size[,min_pages]`. `KernelCfg.page_size` and `KernelCfg.min_pages` set the KV page size and pool size per kernel; the defaults (4096, 16) keep D1 unchanged.

Things to know:

- MPK runtime memory is about 1.77 GB per loaded kernel, independent of batch size and sequence length.
- `max_num_batched_tokens` must be at most 32 on Qwen3-1.7B and 16 on Qwen3-8B: the sm80 attention dispatch covers tokens x (q heads per kv head) up to 64 only.
- `max_seq_length` must be at most 4096: the graph attaches 4096 rows of the RoPE tables.
- Page size must be a multiple of 128 on A100. A 64-token urgent request needs one 128-token page (14 MB) instead of 16 pages of 4096 tokens (7 GB).
- Page size 4096 keeps every request on one page (max_seq <= 4096). Smaller pages hit an MPK bug, fixed by `mpk/patches/0007` but not yet re-tested on the GPU: in the four `tasks/ampere/multitoken_paged_attention_*` kernels (`4_16`, `32_64` and their `split_kv` versions), the 16-byte copy of the page indices into shared memory reads from the start of `paged_kv_indices_buffer` instead of `first_page_pos`. Every request except request 0 with 4 or more pages reads request 0's page indices, so outputs diverge across runs once requests reach their 4th page. Batch 1 and requests with 1 to 3 pages are not affected. KV pool size has no effect (`job_d2_pages.sbatch`: pools of 8 to 64 pages all deterministic).
- Batch 32 (32 x 4096, one page per request) was also not deterministic across runs. This is not explained by the page-index bug and is still open. Batches 8 and 16 were deterministic.
