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
# D3: Deadline-Aware Yield Policy

An urgent request can wait for the background batch, take the whole GPU with a full yield, or run on SMs freed by a partial yield. However, no single action is best: waiting costs over one second, full yield stops the background, and partial yield slows the urgent request by 1.4x to 3.4x. To address this, we introduce SlackPolicy, which selects an action per request from its deadline slack and size.

**Key Idea.** SlackPolicy spends deadline slack on background throughput. It predicts the time to first token (TTFT) of each action (`none`, `partial<w>`, `full`) from a measured cost table, keeps the actions that meet the request's deadline and those of queued urgent requests, and selects the one that costs the background the fewest tokens. `fit_costs.py` builds the cost table from `e2e/partial_yield.py` runs, and `simulate.py` replays `workload/gen.py` schedules.

```bash
cd part_d && mkdir -p results
MPK_A3=~/mirage-a6 sbatch env/job_d3_costs.sbatch
MPK_A3=~/mirage-a6 MODEL=Qwen/Qwen3-8B sbatch env/job_d3_costs.sbatch
python d3_policy/simulate.py --costs d3_policy/costs_8b_measured.json --rates 0.25 1 --deadline-ms 100 250
```

**Setup.** A100 80 GB; Qwen3-1.7B (background batch 8) and Qwen3-8B (background batch 1), max_seq 512; urgent request with a 24-token prompt and 80 tokens; 30 trials per size.

| | Qwen3-1.7B | Qwen3-8B |
|---|---|---|
| partial-yield release, median | 2.1 ms | 7.2 ms |
| urgent time on 16 / 32 / 40 workers, vs full GPU | 2.61x / 1.53x / 1.43x | 3.35x / 1.92x / 1.85x |
| background throughput with 18 / 36 / 48 SMs released | 71% / 61% / 58% | 65% / 57% / 55% |

| model, rate, TTFT deadline | deadlines met: full yield / SlackPolicy | background throughput: full yield / SlackPolicy |
|---|---|---|
| 1.7B, 0.25/s, 100 ms | 100% / 99.3% | 0.981 / 0.989 |
| 1.7B, 1/s, 100 ms | 98.5% / 96.8% | 0.919 / 0.929 |
| 8B, 1/s, 250 ms | 88.1% / 87.9% | 0.769 / 0.769 |

**Results.** On Qwen3-1.7B, SlackPolicy uses partial yield when the deadline has slack and keeps up to 1% more background throughput. On Qwen3-8B, it selects full yield for nearly every request, because partial yield slows the urgent request by 1.85x or more. No action meets a 50 ms TTFT deadline on 8B: the urgent kernel's launch (24.5 ms) and prefill (three 10.6 ms steps) already exceed it.

**Limitations.** Releasing 48 SMs alters the 1.7B background output in up to 5 of 30 runs (18 SMs: 30/30 identical). The 8B background output varies even without yields, so its exact-match check is empty. SlackPolicy runs in simulation and does not yet drive a live serving loop. Offline MPK runs a batch in one launch, so `none` waits for the whole batch.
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

**Setup.** One A100 80 GB. Qwen3-1.7B with background batch 8 (2.2 s alone) and Qwen3-8B with background batch 1 (5.4 s alone); sequence 512, prompt 32. The urgent kernel runs to its 80-token limit: 211 ms (1.7B) and 642 ms (8B) alone. 10 trials per mode and 5 for process kill; a time-slicing run stops at its first hang (6 trials on 1.7B, 3 over two jobs on 8B). Ratios are against the standalone urgent latency in the same run.

| method | 1.7B urgent (vs alone) | 1.7B background cost | 8B urgent (vs alone) | 8B background cost |
|---|---|---|---|---|
| full yield (D1) | 211 ms (1.00x) | none; output identical | 642 ms (1.00x) | none |
| kill and restart, in process | 213 ms (1.01x) | 593 ms lost; batch 1.36x | 644 ms (1.00x) | 1441 ms lost; batch 1.39x |
| kill and restart, process kill | 662 ms (3.14x) | 11.6 s restart; batch 6.81x | 979 ms (1.53x) | 11.0 s restart; batch 3.56x |
| time-slicing | 474 ms (2.25x); 1 of 6 trials hung | batch 1.12x | 2 of 3 trials hung; 1446 ms in the other | - |
| time-slicing with MPS | 1715 ms (8.17x) | none | 4306 ms (6.72x) | none |

| urgent arrivals (Poisson) | 1.7B yield and resume | 1.7B kill and restart | 8B yield and resume | 8B kill and restart |
|---|---|---|---|---|
| 0.25/s | 1.00x | 1.00x | 1.00x | 1.00x |
| 0.5/s | 1.00x | 1.00x | 1.12x | failed (out of GPU memory) |
| 1/s | 1.10x | does not finish (12 restarts) | 2.66x | failed (out of GPU memory) |
| 2/s | 1.76x | does not finish (12 restarts) | does not finish (time cap) | failed (out of GPU memory) |

**Results.** Full yield serves the urgent request at its standalone latency without losing background work. In-process kill matches that latency but discards 593 ms (1.7B) and 1441 ms (8B) of progress per arrival; at one arrival per second or more, the 1.7B batch never completes, whereas yield and resume finishes 1.10x to 1.76x slower. Killing the process costs an 11 s restart. Time-slicing raises urgent latency 2.25x on 1.7B and hangs on 8B, and with MPS the urgent request waits for the batch (8.17x and 6.72x).

**Limitations.** `kill` stops the background with MPK's yield and excludes the reload, so it is a best case; `killproc` is the real kill. Each `kill` reload leaks about one kernel of GPU memory (about 8.5 GB on 8B) until the process exits, so the 8B storm runs out of GPU memory from 0.5/s. An earlier run on A100 40 GB PCIe nodes gave higher process-kill numbers (548 ms, 38 s restart); the table uses the 80 GB runs.

# D5: Live Serving Evaluation

D5 runs the yield policies in the live serving loop. `e2e/run_e2e.py` gains TTFT and deadline accounting, a `partial` policy (the urgent request runs on SMs released with partial yield) and a `slack` policy (D3's `SlackPolicy` with the measured cost tables in `d3_policy/costs_*_measured.json`). Urgent requests arrive from `workload/gen.py`: Poisson at 0.25, 0.5, 1 and 2 req/s, and the bursty preset. Each setting runs for 60 s with 3 seeds; requests are pooled over seeds.

```bash
cd part_d && mkdir -p results
bash env/submit_d5.sh                                   # 1.7B and 8B: smoke run, then one array task per seed
MODEL=Qwen/Qwen3-8B sbatch --array=0-2 env/job_d5.sbatch  # one model by hand
python d5_eval/analyze.py results/d5_Qwen3-1.7B           # summary table and summary.csv
sbatch env/job_d5_check.sbatch                          # background-output check against the original loop
python tests/run_d5_fake.py                             # CPU test against a fake MPK
```

`job_d5.sbatch` skips runs whose JSON already exists, so a requeued or failed array task resumes where it stopped. Defaults: deadline 100 ms and partial-yield urgent kernels of 16 and 32 workers (18 and 36 released SMs) on 1.7B; deadline 250 ms and 32 workers on 8B.

**Setup.** One A100 80 GB; Qwen3-1.7B background batch 8 and Qwen3-8B background batch 1, sequence 512, prompt 32. The deadline is on time to first token (TTFT). `wait` lets the batch finish, `preempt` is full yield, `partial` releases 36 SMs to a 32-worker urgent kernel, and `slack` chooses per request.

| 1.7B, deadline 100 ms | wait | full yield | partial | slack |
|---|---|---|---|---|
| deadline met, 0.25/s | 2.6% | 97.4% | 97.4% | 87.2% |
| deadline met, 0.5/s | 4.6% | 90.8% | 88.5% | 81.6% |
| deadline met, 1/s | 2.3% | 86.6% | 76.2% | 76.7% |
| deadline met, 2/s | 1.4% | 76.1% | 58.6% | 70.4% |
| deadline met, bursty | 0.0% | 61.6% | 42.5% | 42.5% |
| TTFT p50, 0.25 to 2/s | 0.99 to 1.40 s | 24 to 33 ms | 36 to 58 ms | 38 to 45 ms |
| background tok/s vs wait | 1.000 | 0.990 to 1.001 | 1.006 to 1.096 | 1.005 to 1.016 |

| 8B, deadline 250 ms | wait | full yield | partial | slack |
|---|---|---|---|---|
| deadline met, 0.25/s | 2.6% | 94.9% | 79.5% | 87.2% |
| deadline met, 0.5/s | 0.0% | 81.6% | 55.2% | 74.7% |
| deadline met, 1/s | 1.7% | 58.1% | 20.3% | 46.5% |
| deadline met, 2/s | 0.0% | 11.3% | 1.1% | 2.0% |
| deadline met, bursty | 0.0% | 32.9% | 21.9% | 21.9% |
| background tok/s vs wait, 1/s | 1.000 | 0.952 | 0.867 | 0.937 |

**Results.** Full yield meets at least as many deadlines as any other policy in every setting: 76 to 97% on 1.7B against 1 to 5% for `wait`, with background throughput within 1% of `wait`. Partial yield raises 1.7B background throughput by up to 9.6% but meets fewer deadlines, and on 8B at 1/s it loses on both: the 32-worker urgent kernel is 1.92x slower, which pushes urgent load past the GPU's capacity. On 8B at 2/s, urgent work alone exceeds the GPU's capacity (0.64 s per request at 2 req/s), so no policy keeps up.

**Things to know.**

- The urgent kernel runs to its 80-token sequence limit, not to the workload's output length, so each urgent request takes 211 ms (1.7B) or 642 ms (8B) at full GPU.
- `slack` never meets more deadlines than full yield. It picks the action with the lowest predicted background cost among those predicted to meet the deadline, so it often chooses partial yield (72 of 172 requests on 1.7B at 1/s), which serves the urgent request more slowly than full yield.
- Background batches are not always identical to an uninterrupted run in the live loop, including in the original loop without D5's changes (`job_d5_check.sbatch`: same node, 3 seeds, 1.7B at 2/s and 8B at 0.5/s):

| loop | 1.7B wait | 1.7B full yield | 8B wait | 8B full yield |
|---|---|---|---|---|
| original `run_e2e.py` | 56/56 | 47/53 | 11/24 | 5/24 |
| D5, no partial-yield kernels | 55/55 | 50/53 | 5/24 | 3/23 |
| D5, partial-yield kernels loaded | 52/55 | 50/53 | 0/24 | 4/24 |
