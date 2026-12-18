# Revocable Megakernels

An MPK megakernel holds every SM on the GPU until its batch finishes, so an urgent request has to wait behind it. CUDA stream priorities don't help because they can't interrupt a running kernel. We added yield and resume to MPK: on request the megakernel stops at a task boundary, saves its scheduler state on the GPU, exits, and later relaunches and continues from where it stopped. Partial yield goes further and frees only some SMs, so the background batch keeps running on the rest while the urgent request runs.

## Results (A100 80GB)

Overhead (Qwen3-1.7B batch 8 and Qwen3-8B batch 1, 30 runs each, up to 100 yields per run):

- One yield plus resume costs 0.14 ms on 1.7B and 0.19 ms on 8B, so 100 yields add under 1% to a run.
- A yield takes about 0.07 ms at the median and under 1 ms at worst.
- Output is identical to a run with no yields.

Urgent request arriving during an 8B background batch:

| policy | urgent latency | background tok/s while urgent runs |
|---|---|---|
| urgent alone on the GPU | 642 ms | - |
| stream priority (stock MPK) | 9479 ms | 558 (urgent waits for the batch to finish) |
| static SM split | 1223 ms | 382 (450 when alone, vs 609 with the full GPU) |
| yield at the next decode step (iteration boundary) | 645 ms | 0 |
| yield at the next task (ours) | 642 ms | 0 |
| partial yield (ours) | 1191 ms | 361 |

On 1.7B the same comparison gives 1726 ms for stream priority, 325 ms for the static split, 213 ms for iteration-boundary yield, 211 ms for task-boundary yield, and 303 ms for partial yield. Waiting for the end of the decode step adds only about 2.5–3 ms, because MPK decode steps are short.

On 1.7B, MPK decodes at about 1730 tok/s, compared with 865 tok/s for Hugging Face with torch.compile.

Repeated-yield robustness: 140 random yields over 3 runs, about 5.7M tasks per run. The task log showed no lost or duplicated tasks, and the output matched the run with no yields.

Known issue: partial yield sometimes changes the background output when the background keeps running on fewer workers until the batch ends. This happened in 3 of 10 runs on 1.7B in one job, after 23 of 23 correct runs before. The B5 branch shows the same behaviour, and the changed token is not a near-tie, so it isn't rounding. The cause is still unknown. Full yield doesn't have this problem.

Known issue: in drain mode (`MPK_YIELD_MODE=drain`), 100 back-to-back yields can hang. Task mode, which is the default, does not have this problem.

## Layout

| path | what |
|---|---|
| `include/`, `src/`, `tests/` | toy persistent megakernel used to prototype the scheduler, ring-buffer queue, watchdog and yield/resume |
| `tools/` | correctness checker for per-task logs |
| `mpk/` | our MPK changes as patches on upstream `ed771bda`, plus setup scripts |
| `e2e/` | end-to-end tests on real models: partial yield, baselines, A4 task log, A5 overhead, 8B scale |
| `profiling/` | MPK profiling (C2) and the first yield/resume tests (A3) |
| `workload/` | request schedule generator |
| `part_d/` | precompiled urgent-request path (D1) |
| `scripts/` | toy megakernel and checker jobs |

## Running on Unity

Build the patched MPK once (see `mpk/README.md`). Then submit jobs from the repo root. Results go to `results/` and logs to `logs/`.

```bash
mkdir -p logs
sbatch e2e/partial_yield.sbatch    # urgent latency under partial and full yield
sbatch e2e/baselines.sbatch        # stream priority and static split
sbatch e2e/a4_task_log.sbatch      # repeated yields, checked with the task log
sbatch e2e/a5_overhead.sbatch      # yield latency and cost per yield
sbatch e2e/scale8b.sbatch          # everything above on Qwen3-8B
sbatch e2e/hf_baseline.sbatch      # Hugging Face baseline
sbatch scripts/test_a100.sbatch    # toy megakernel and checker
python workload/test_gen.py        # CPU only
```

Set `MPK_YIELD_MODE=task` (the default) or `drain`, and set `MPK_PARTIAL_YIELD=0` to turn partial yield off.

## References

- Cheng et al., MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs, OSDI 2026.
- Coppock et al., LithOS: An Operating System for Efficient Machine Learning on GPUs, SOSP 2025.
- Fan et al., GPreempt: GPU Preemptive Scheduling Made General and Efficient, USENIX ATC 2025.
- Qiao et al., ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving, 2024.
- Hsieh et al., FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity, 2026.
