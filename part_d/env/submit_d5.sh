#!/bin/bash
# Queue the D5 evaluation for both models: a short smoke run per model, then one job per seed.
# The seed jobs start only if that model's smoke run finished with every run succeeding.
# Usage (from part_d):  bash env/submit_d5.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
for MODEL in Qwen/Qwen3-1.7B Qwen/Qwen3-8B; do
  name=$(basename "$MODEL")
  smoke=$(MODEL=$MODEL STRICT=1 SEEDS=0 RATES=1 DURATION=20 OUT=results/d5smoke_$name \
          sbatch --parsable --job-name="d5smoke-$name" --time=01:30:00 env/job_d5.sbatch)
  sweep=$(MODEL=$MODEL sbatch --parsable --job-name="d5-$name" --array=0-2 \
          --dependency=afterok:$smoke --kill-on-invalid-dep=yes env/job_d5.sbatch)
  echo "$name: smoke job $smoke, sweep array $sweep (seeds 0-2, starts after the smoke job succeeds)"
done
