# B5 — partial yield inside MPK ("worker release")

Patch: `mpk/patches/0005-worker-release.patch` (on top of 0001–0004, mirage `ed771bda`).
Release logic: `include/mirage/persistent_kernel/worker_release.cuh`.
CPU model of the protocol: `mpk/tests/release_protocol_sim.cpp`.
GPU test: `profiling/b5_release_test.py` / `.sbatch`.

## What it does
While an MPK decode is running, give K worker SMs back to the GPU, keep the
other workers **and all scheduler warps** running, and later bring the workers back.
Unlike patch 0004 (full yield: everything stops, then resumes) the kernel never stops.

Python (on `PersistentKernel`):
    ids = pk.release_workers(k)          # non-blocking; returns ids asked to leave
    pk.wait_for_released(ids)            # or poll pk.worker_states() == 4 (RELEASED)
    ... other work runs on the freed SMs ...
    pk.rejoin_workers(ids)

## Why it is not the toy kernel's mechanism
MPK has one task queue per worker and each scheduler warp is the only writer of its
own range of queues. A worker that just disappears strands its queued tasks.
Moving them to another queue can deadlock (workers run their queue in order and block
on a task's dependency event; a moved task can land behind a task that waits for it).

## Protocol ("drain release", nothing is moved)
1. host sets `worker_release_req[w]`
2. the owning scheduler warp, only if its range keeps >= 1 live worker, publishes
   `worker_release_cursor[w] = next_free+1` (its own write position, so every task ever
   queued for w is below it) and stops assigning to w
3. w finishes its queue in order; when everything below the cursor is consumed it
   writes its checkpoint, sets state RELEASED and exits -> SM free
4. rejoin: host clears req, then cursor, sets ACTIVE, launches a worker for the slot with
   `resume_mode=1` on a separate non-blocking stream; scheduler sees cursor==0 and
   assigns to it again

## Validation done so far
* CPU protocol model: 300/300 randomized runs clean, 8/8 seeded mutants caught
  (invariants: no queue write to a releasing worker, drained at leave, no release
  without request, >= 1 live worker per scheduler, rejoin gets tasks again).
* Syntax check of the patched headers with clang (CUDA host+device passes): no new errors
  vs. the unpatched tree (cutlass headers absent in the sandbox, so task code was stubbed).
* The patch applies cleanly on base + 0001–0004.

## First A100 run (job 2972454, Qwen3-1.7B)
* Compiles and runs. One release+rejoin per run worked: latency 0.8-3.3 ms, R=1 tokens identical.
* FAILED: the 2nd release request in every run never completed (timeout), runs took ~60 s
  instead of 1.8 s, and R=8 tokens differed from the baseline after one cycle.
* Found by code reading: the rejoined worker kernel ran on the same stream as all later host
  commands (request / state read / rejoin copies), so they queued behind it until the decode
  ended; a second rejoin would also have queued behind the first. Fixed: copies use their own
  command stream, every rejoin launches on a fresh stream.
* Rerun (job 3073635) with the stream fix: R=1 all PASS (5/50/20 cycles complete, tokens identical,
  ~2-3% overhead, release latency 0.6-4 ms). R=8: once/k=1 identical, 50 cycles and k=16 DIFFERENT
  (same divergence point, request 1 pos 80). Freed SMs ran 1081 matmuls in 0.57 s (--urgent).
  The `urgent` timeouts were mostly test artifacts (cuBLAS warm-up inside the release window took 3.4 s).
* NOT known yet whether this also explains the R=8 token mismatch. The rerun includes
  diagnostics (`once_R1`, `once_R8`, `rel1_R8`: a single release+rejoin, and one worker only).

## Limits (by design)
* Single GPU, split worker/scheduler launch only (others return `cudaErrorNotSupported`).
* At most `num_workers - num_schedulers` workers can be released (each scheduler keeps one).
* Release latency = time to drain the worker's queue (up to 16 loaded tasks plus whatever
  the scheduler already queued). Measured by the test; this is the B5 number to report.
* Rejoin before a full yield (`request_revocation`) — the two are not combined yet.
* `prompt_lookup` uses blockIdx.x as worker id; not remapped.
* The checker (B1) is not wired into MPK task logging yet; correctness here is
  token-identical output vs. an uninterrupted run (same method as A3).
* B6 (task-size / lm_head experiment) is separate follow-up.

## Run
    mpk/setup_mpk.sh ~/mirage-b5            # base + 0001..0005
    export MPK_B5=~/mirage-b5
    mkdir -p logs && sbatch profiling/b5_release_test.sbatch
Pass condition: `COMPARE PASS` for both R=1 and R=8 groups, `released_ok: true`,
`cycles_done` > 0 in each release run.

## Task trace (patch 0006) and the R=8 token differences

R=1 release runs are token-identical to the baseline in every run. At R=8 (Qwen3-1.7B, 1-token
prompt, 511 steps), releasing >= 8 workers around decode step ~80 (time ~300 ms) changes the
output in a timing-dependent way (k=1, k=8 with a 2 ms hold, other times and a pure matmul load
do not). A single run's tokens cannot say whether a task was lost, run twice, or ran too early, so
patch 0006 adds an optional per-task trace to the workers:

* `MPK_TASK_TRACE=<records>` (env, read at init) allocates a device buffer; each worker writes one
  56-byte record per task: start/end `%globaltimer` (start after the dependency wait, end before
  the event trigger), task position, iteration (= decode step), launch id (0 main, >0 rejoin),
  SM, logical worker id, and the dependent/trigger event ids. Off by default (no cost).
* `PersistentKernel.task_trace()` returns the records; `profiling/b5_release_test.py` saves
  `<stem>.trace.npy` when the env var is set.
* `tools/mpk_trace_to_b1.py` converts them to the B1 `TaskRecord` format and runs the unmodified
  `tools/checker.py`: graph from the uninterrupted reference (deps = tasks that trigger the event a
  task waits on), exactly-once per (step, task) over the whole run, dependency order with real
  timestamps, and worker-slot overlap across launches (a rejoined worker must never overlap the
  original). `--window A B` limits the slow pure-python B1 pass to steps A..B-1.
  `tools/selftest_mpk_trace.py` checks the adapter on synthetic traces (clean pass; lost task, task
  run twice, early start and worker overlap are each caught).
* `profiling/b5_trace_test.sbatch` runs the failing and the passing release configurations with the
  trace on and checks them.

Limits: tracing adds a global atomic per task and can change timing; globaltimer is coarse
(ties are accepted by B1); not compile-tested here (no nvcc), only clang-syntax-checked.
