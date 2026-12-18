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

# D4: Prior-Work Preemption on MPK

Existing GPU preemption either discards work (REEF-style kill and restart) or shares the GPU in time (hardware time-slicing). However, a megakernel holds every SM for the whole batch, so neither applies cleanly. We measure both on MPK against full yield with `d4_baselines/prior_work.py`, using the trial method of `e2e/baselines.py` (one urgent request arriving 5 to 60% into the background batch).

1. `kill`: the background stops at once, its progress is dropped, and the batch restarts after the urgent request. The kernel reload is excluded, so this is the best case.
2. `killproc`: the background process is killed with SIGKILL; the urgent request runs in a second, preloaded process.
3. `timeslice`: background and urgent kernels run in two processes and the GPU time-slices between them (`--mps` with the MPS daemon).
4. `storm`: Poisson urgent arrivals during one batch, kill and restart against yield and resume.

```bash
cd part_d && mkdir -p results
sbatch env/job_d4.sbatch
python tests/run_d4_fake.py
```

**Setup.** Qwen3-1.7B on A100; background batch 8 (about 2.2 s alone); urgent request 210 to 235 ms alone, depending on the node; 10 trials for kill and MPS, 6 for time-slicing. Ratios are against the standalone urgent latency measured in the same run.

| method | urgent latency (vs alone) | preemption delay | background cost |
|---|---|---|---|
| full yield (D1) | 210 ms (1.00x) | 0.08 ms | paused during the urgent request; output identical |
| kill and restart, in process | 213 ms (1.01x) | 0.06 ms | 592 ms of work lost; batch 1.37x slower |
| kill and restart, process kill | 548 ms | 300 ms until the GPU is free | 38 s restart; batch 17x slower |
| time-slicing | 535 ms (2.3x) | none | 822 vs 1558 tok/s during the urgent request; batch 1.12x slower |
| time-slicing with MPS | 1905 ms (8x) | waits for the batch (10/10) | none |

| urgent arrivals | batch slowdown, yield and resume | batch slowdown, kill and restart |
|---|---|---|
| 1/s | 1.10x | does not finish (12 restarts) |
| 2/s | 1.76x | does not finish (12 restarts) |

**Results.** Full yield serves the urgent request at its standalone latency without losing background work. Kill and restart matches that latency but discards a median 592 ms of progress; at one arrival per second or more, the batch never completes, whereas yield and resume finishes 1.10x to 1.76x slower. Killing the process frees the GPU only after 300 ms and costs a 38 s restart. Time-slicing raises urgent latency 2.3x, and with MPS the urgent request waits for the whole batch.

**Limitations.** `kill` stops the background with MPK's yield, so its 0.06 ms stop is a best case; `killproc` is the real kill. Time-slicing hung in 1 of 6 trials. All modes use Qwen3-1.7B, on a mix of A100 40 GB PCIe and 80 GB SXM4 nodes.
