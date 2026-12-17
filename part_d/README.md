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

# D4: prior-work preemption on MPK

`d4_baselines/prior_work.py` measures preemption schemes from prior work on the same setup as `e2e/baselines.py` (same prompts, kernel configs and trial method: one urgent request arriving 5 to 60% into the background batch).

- `kill`: REEF-style kill and restart. The background kernel is stopped at once, its progress is dropped, the urgent request runs, and the background batch restarts from the beginning. The kernel reload needed to drop the checkpoint is timed separately and excluded, so this is the best case for kill and restart.
- `storm`: Poisson urgent arrivals during one background batch, kill and restart against yield and resume on the same arrival schedule. Reports background completion time against arrival rate.
- `killproc`: the background runs in its own process, which is killed with SIGKILL. The urgent request runs in a second process that already has its kernel loaded, then a new background process starts. Reports time until the GPU is free, restart cost and lost work.
- `timeslice`: background and urgent kernels in two processes, so the GPU time-slices between them. `--mps` labels a run with the MPS daemon started by the job.

```bash
cd part_d && mkdir -p results
sbatch env/job_d4.sbatch                                                      # Qwen3-1.7B
MODEL=Qwen/Qwen3-8B SEQ=1024 sbatch --constraint=a100-80g env/job_d4.sbatch   # 8B; two processes need 80 GB
python tests/run_d4_fake.py                                                   # CPU test against a fake MPK
```

`kill` and `storm` run each trial (and each storm rate and policy) in its own process: reloading a background kernel inside one process keeps the previous kernel's device memory, which ran out after 8 reloads on a 40 GB card. In `storm`, kill and restart stops after `--max-restarts` (default 12) and is reported as not finishing. `timeslice` and `killproc` load the weights once per process. `timeslice` records a trial as hung if the urgent request has not finished after `--hang-s` (default 60 s), then kills the background process and continues.
