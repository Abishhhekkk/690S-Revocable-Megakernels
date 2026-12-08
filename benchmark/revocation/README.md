# A5: MPK yield and resume measurements

This harness records the A5 measurements in JSON Lines format. It targets the
offline Qwen3-1.7B MPK decode on the A100 specified by the project plan. It
does not turn on the A4 per-task logger or MPK profiling; leave both disabled
for timing runs to avoid perturbing the result.

A4 still needs a successful generated CUDA build and correctness run before its
performance numbers should be treated as final.

## Measurements

- `request_to_stopped_ns`: host time from requesting revocation until
  `wait()` confirms both persistent streams have stopped. This is the measured
  yield latency.
- `request_api_ns`: host time spent in the revocation request call.
- `drain_after_request_ns`: remaining time in `wait()` after the request
  call returns.
- `resume_launch_enqueue_ns`: host time for each `PersistentKernel()` call
  that relaunches after a yield. This measures host enqueue cost; device
  scheduling and work are reflected in end-to-end timing.
- `overhead_vs_uninterrupted_ns`: paired estimate
  `(yield/resume elapsed - deliberate sleep time) - uninterrupted elapsed`.
  Compare medians across repeated trials. Negative samples can occur from
  ordinary runtime variance; retain the raw samples.

All timestamps use the host monotonic clock. The benchmark's synchronous
`wait()` calls make each boundary observable. These measurements do not
include per-task logging and cannot replace the separate A4 exactly-once and
output-equivalence checks.

## Run from the Qwen3 demo

The demo has A5 flags, so no source editing is needed. Run one baseline and
one yield/resume trial with identical arguments and the same trial number.
Both use a fresh process and append rows to one dataset:

```bash
set -euo pipefail
OUT=/tmp/a5_qwen3_a100.jsonl
COMMON="--use-mirage --model Qwen/Qwen3-1.7B --ignore-eos --max-new-tokens 32"

python demo/qwen3/demo.py $COMMON --a5-baseline --a5-trial 0 --a5-output "$OUT"
python demo/qwen3/demo.py $COMMON --a5-yield-delays-ms 5 5 5 --a5-trial 0 --a5-output "$OUT"
python benchmark/revocation/a5_benchmark.py --summarize "$OUT"
```

For a quick first check, run those commands with trial 0. Once they succeed,
collect repeated pairs (for example, trials 1 through 4) with this loop:

```bash
for trial in 1 2 3 4; do
  python demo/qwen3/demo.py $COMMON --a5-baseline --a5-trial "$trial" --a5-output "$OUT"
  python demo/qwen3/demo.py $COMMON --a5-yield-delays-ms 5 5 5 --a5-trial "$trial" --a5-output "$OUT"
done
python benchmark/revocation/a5_benchmark.py --summarize "$OUT"
```

Keep all arguments the same between paired runs. If the model is stored locally, replace
`--model Qwen/Qwen3-1.7B` with `--model-path /path/to/Qwen3-1.7B`.

The delay values request revocation after each active interval. If the kernel
finishes first, the harness records a failed yield trial; do not count that
row as a successful sample. The demo writes baseline and yield/resume records
to JSONL, and the summarize command reports paired overhead when trial number
and workload metadata match. Compilation and model loading happen before
timing starts. Keep profiling and task logging disabled during timing runs.


Run enough independent processes/trials to characterize variance, and report
the median plus raw samples. Record any failures and the exact command,
model/input sizes, scheduler counts, GPU, driver/CUDA version, and repository
commit alongside the dataset.
