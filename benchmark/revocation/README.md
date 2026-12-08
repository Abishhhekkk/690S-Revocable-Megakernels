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

## Run from the existing Qwen3 workload

After compiling the `mpk` object in your Qwen3 demo, run the harness around
that object. Pass a `reset_inputs` callback that restores the same prompt and
decode metadata before every baseline and yield/resume trial. Warm up both the
uninterrupted and yield/resume paths first, then restore the input state before
calling `run()`; do not include compilation or model loading in the timed runs.

```python
import sys
sys.path.insert(0, "benchmark/revocation")
from a5_benchmark import A5Benchmark

bench = A5Benchmark(
    mpk,
    workload="Qwen3-1.7B/A100",
    output_path="/tmp/a5_qwen3_a100.jsonl",
    metadata={
        "model": "Qwen3-1.7B",
        "gpu": "A100",
        "prompt_tokens": prompt_len,
        "max_new_tokens": output_len,
        "num_workers": num_workers,
        "num_local_schedulers": num_schedulers,
        "num_remote_schedulers": 0,
    },
    reset_inputs=reset_inputs,
)
summary = bench.run(repeats=10, yield_delays_ms=(5.0, 5.0, 5.0))
print(summary)
```

The delay is the active run interval before each revocation request. Choose an
interval that is shorter than the workload's remaining runtime; if the kernel
finishes first, the trial is not a meaningful yield/resume sample. The A5 harness checks the boolean returned by `wait()` and marks the trial
failed if the kernel completed normally instead of stopping for revocation.
Do not include failed trials in the reported medians; retain them in the JSONL
file as failure evidence. The harness
writes baseline, yield/resume, paired-overhead, and summary records as JSONL.
It also records GPU/Python/Torch versions and the checked-out Git revision.
Keep the complete JSONL file, including failures, as the A5 dataset for Vijay.

Run enough independent processes/trials to characterize variance, and report
the median plus raw samples. Record any failures and the exact command,
model/input sizes, scheduler counts, GPU, driver/CUDA version, and repository
commit alongside the dataset.
