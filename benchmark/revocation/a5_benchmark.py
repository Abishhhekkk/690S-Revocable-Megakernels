"""A5 timing harness for MPK yield and resume measurements.

This records host-observed revocation and relaunch latency around an already
compiled PersistentKernel. It does not enable per-task logging, so the detailed
A4 checker instrumentation does not perturb these timings.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional


def _environment() -> dict:
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch

        result["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            result["gpu_name"] = torch.cuda.get_device_name()
            result["cuda_runtime_version"] = torch.version.cuda
    except Exception as exc:  # Metadata should not prevent a benchmark run.
        result["torch_metadata_error"] = repr(exc)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        result["git_commit"] = head
        result["git_dirty"] = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except Exception:
        result["git_commit"] = None
        result["git_dirty"] = None
    return result


class A5Benchmark:
    """Measure uninterrupted and repeated yield/resume runs of one MPK object.

    The kernel must be compiled in offline mode and be idle before each call.
    Pass reset_inputs to restore the same prompt and metadata before each
    trial. Timings use the host monotonic clock and include Python/CUDA API
    overhead. The resume launch metric is the host time spent submitting the
    relaunch; GPU scheduling delay is included in end-to-end timing.
    """

    def __init__(
        self,
        kernel,
        workload: str,
        output_path: str | Path,
        metadata: Optional[dict] = None,
        reset_inputs: Optional[Callable[[], None]] = None,
    ):
        self.kernel = kernel
        self.workload = workload
        self.output_path = Path(output_path)
        self.metadata = dict(metadata or {})
        self.reset_inputs = reset_inputs
        self.run_id = str(uuid.uuid4())
        self.environment = _environment()

    @staticmethod
    def _sync() -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _prepare_trial(self) -> None:
        # Ensure previous work is finished before resetting tensors.
        self._sync()
        if self.reset_inputs is not None:
            self.reset_inputs()
            self._sync()

    def _write(self, record: dict) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()

    def _base_record(self, trial: int, scenario: str) -> dict:
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "trial": trial,
            "scenario": scenario,
            "workload": self.workload,
            "metadata": self.metadata,
            "environment": self.environment,
        }

    def measure_uninterrupted(self, trial: int) -> dict:
        """Measure one complete, uninterrupted execution."""
        self._prepare_trial()
        start = time.perf_counter_ns()
        launch_start = time.perf_counter_ns()
        try:
            self.kernel()
            launch_end = time.perf_counter_ns()
            was_revoked = self.kernel.wait()
            end = time.perf_counter_ns()
            if was_revoked:
                raise RuntimeError("uninterrupted baseline was revoked")
            record = self._base_record(trial, "uninterrupted")
            record.update(
                status="ok",
                initial_launch_enqueue_ns=launch_end - launch_start,
                total_elapsed_ns=end - start,
            )
        except Exception as exc:
            record = self._base_record(trial, "uninterrupted")
            record.update(status="failed", stage="launch_or_wait", error=repr(exc))
            self._write(record)
            raise
        self._write(record)
        return record

    def measure_yield_resume(
        self, trial: int, yield_delays_ms: Iterable[float]
    ) -> dict:
        """Yield after each requested active interval, then resume to completion.

        Each delay is measured after a launch or resume and while the GPU kernel
        is active. The sequence [d1, d2, ...] requests that many yields.
        """
        delays = [float(delay) for delay in yield_delays_ms]
        if any(delay < 0 for delay in delays):
            raise ValueError("yield delays must be non-negative")
        self._prepare_trial()
        start = time.perf_counter_ns()
        initial_launch_enqueue_ns = None
        resume_launch_enqueue_ns = []
        yields = []
        stage = "initial_launch"
        try:
            launch_start = time.perf_counter_ns()
            self.kernel()
            launch_end = time.perf_counter_ns()
            initial_launch_enqueue_ns = launch_end - launch_start

            for yield_index, delay_ms in enumerate(delays):
                stage = f"yield_{yield_index}"
                delay_start = time.perf_counter_ns()
                time.sleep(delay_ms / 1000.0)
                delay_end = time.perf_counter_ns()

                request_start = time.perf_counter_ns()
                self.kernel.request_revocation()
                request_end = time.perf_counter_ns()
                was_revoked = self.kernel.wait()
                drained = time.perf_counter_ns()

                yields.append(
                    {
                        "yield_index": yield_index,
                        "requested_delay_ms": delay_ms,
                        "actual_delay_ns": delay_end - delay_start,
                        "request_api_ns": request_end - request_start,
                        "drain_after_request_ns": drained - request_end,
                        "request_to_stopped_ns": drained - request_start,
                        "revocation_observed": bool(was_revoked),
                    }
                )
                if not was_revoked:
                    raise RuntimeError(
                        "kernel completed before revocation stopped it; discard this yield trial"
                    )

                stage = f"resume_{yield_index}"
                resume_start = time.perf_counter_ns()
                self.kernel()
                resume_end = time.perf_counter_ns()
                resume_launch_enqueue_ns.append(resume_end - resume_start)

            stage = "final_wait"
            was_revoked = self.kernel.wait()
            end = time.perf_counter_ns()
            if was_revoked:
                raise RuntimeError("resumed workload did not complete normally")
            record = self._base_record(trial, "yield_resume")
            total_delay_ns = sum(y["actual_delay_ns"] for y in yields)
            record.update(
                status="ok",
                yield_count=len(yields),
                yields=yields,
                initial_launch_enqueue_ns=initial_launch_enqueue_ns,
                resume_launch_enqueue_ns=resume_launch_enqueue_ns,
                total_elapsed_ns=end - start,
                intentional_delay_ns=total_delay_ns,
                active_elapsed_excluding_delays_ns=(end - start) - total_delay_ns,
            )
        except Exception as exc:
            record = self._base_record(trial, "yield_resume")
            record.update(
                status="failed",
                stage=stage,
                error=repr(exc),
                yield_count=len(yields),
                yields=yields,
                initial_launch_enqueue_ns=initial_launch_enqueue_ns,
                resume_launch_enqueue_ns=resume_launch_enqueue_ns,
            )
            self._write(record)
            raise
        self._write(record)
        return record

    def run(
        self,
        repeats: int = 5,
        yield_delays_ms: Iterable[float] = (5.0, 5.0, 5.0),
    ) -> dict:
        """Write paired baseline/yield-resume trials and return summary stats."""
        if repeats < 1:
            raise ValueError("repeats must be at least one")
        if self.reset_inputs is None:
            raise ValueError(
                "paired A5 measurements require reset_inputs to restore the same decode input"
            )
        delays = tuple(yield_delays_ms)
        baselines = []
        overheads = []
        yield_latencies = []
        resume_launches = []
        for trial in range(repeats):
            base = self.measure_uninterrupted(trial)
            yielded = self.measure_yield_resume(trial, delays)
            baselines.append(base["total_elapsed_ns"])
            overhead = yielded["active_elapsed_excluding_delays_ns"] - base["total_elapsed_ns"]
            overheads.append(overhead)
            yield_latencies.extend(y["request_to_stopped_ns"] for y in yielded["yields"])
            resume_launches.extend(yielded["resume_launch_enqueue_ns"])
            self._write({
                "schema_version": 1,
                "run_id": self.run_id,
                "trial": trial,
                "scenario": "paired_overhead",
                "workload": self.workload,
                "metadata": self.metadata,
                "environment": self.environment,
                "status": "ok",
                "baseline_total_ns": base["total_elapsed_ns"],
                "yield_resume_total_ns": yielded["total_elapsed_ns"],
                "intentional_delay_ns": yielded["intentional_delay_ns"],
                "overhead_vs_uninterrupted_ns": overhead,
            })
        summary = {
            "schema_version": 1,
            "run_id": self.run_id,
            "scenario": "summary",
            "workload": self.workload,
            "metadata": self.metadata,
            "environment": self.environment,
            "status": "ok",
            "repeats": repeats,
            "yield_delays_ms": list(delays),
            "baseline_median_ns": int(statistics.median(baselines)),
            "yield_latency_median_ns": int(statistics.median(yield_latencies)) if yield_latencies else None,
            "resume_launch_enqueue_median_ns": int(statistics.median(resume_launches)) if resume_launches else None,
            "pause_resume_overhead_vs_uninterrupted_median_ns": int(statistics.median(overheads)),
            "pause_resume_overhead_vs_uninterrupted_samples_ns": overheads,
        }

        self._write(summary)
        return summary


def summarize_jsonl(path: str | Path) -> dict:
    """Summarize separate baseline and yield/resume demo runs from one JSONL."""
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            if record.get("scenario") in ("uninterrupted", "yield_resume"):
                records.append(record)

    def key(record):
        return (record.get("trial"), json.dumps(record.get("metadata", {}), sort_keys=True))

    baselines = {}
    yielded_runs = {}
    failures = 0
    for record in records:
        if record.get("status") != "ok":
            failures += 1
            continue
        dest = baselines if record["scenario"] == "uninterrupted" else yielded_runs
        dest.setdefault(key(record), []).append(record)

    baseline_values = [r["total_elapsed_ns"] for rs in baselines.values() for r in rs]
    yield_values = [r["active_elapsed_excluding_delays_ns"] for rs in yielded_runs.values() for r in rs]
    yield_latencies = [
        y["request_to_stopped_ns"]
        for rs in yielded_runs.values()
        for r in rs
        for y in r.get("yields", [])
        if y.get("revocation_observed")
    ]
    resume_launches = [
        duration
        for rs in yielded_runs.values()
        for r in rs
        for duration in r.get("resume_launch_enqueue_ns", [])
    ]
    paired_overheads = []
    for pair_key, base_records in baselines.items():
        resume_records = yielded_runs.get(pair_key, [])
        if len(base_records) == 1 and len(resume_records) == 1:
            paired_overheads.append(
                resume_records[0]["active_elapsed_excluding_delays_ns"]
                - base_records[0]["total_elapsed_ns"]
            )

    result = {
        "status": "ok" if baseline_values and yield_values else "incomplete",
        "baseline_runs": len(baseline_values),
        "yield_resume_runs": len(yield_values),
        "failed_runs": failures,
        "paired_trials": len(paired_overheads),
        "baseline_median_ns": int(statistics.median(baseline_values)) if baseline_values else None,
        "yield_latency_median_ns": int(statistics.median(yield_latencies)) if yield_latencies else None,
        "resume_launch_enqueue_median_ns": int(statistics.median(resume_launches)) if resume_launches else None,
        "pause_resume_overhead_vs_uninterrupted_median_ns": (
            int(statistics.median(paired_overheads)) if paired_overheads else None
        ),
        "pause_resume_overhead_vs_uninterrupted_samples_ns": paired_overheads,
    }
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize A5 Qwen3 JSONL measurements")
    parser.add_argument("--summarize", required=True, help="Path to the A5 JSONL dataset")
    args = parser.parse_args()
    print(json.dumps(summarize_jsonl(args.summarize), indent=2, sort_keys=True))
