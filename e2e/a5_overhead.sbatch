#!/bin/bash
# A5 performance measurements on the current tree (patches 0001-0006): yield latency, resume
# call, cost per yield+resume cycle (0-100 yields, 5 reps, no pause), task and drain mode,
# on Qwen3-1.7B batch 8 and Qwen3-8B batch 1 (deterministic, so also the 8B identical check).
# One CSV for Vijay: results/a5-<job>/a5_runs.csv
#   mkdir -p logs && sbatch e2e/a5_overhead.sbatch
#SBATCH --job-name=c_a5_overhead
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PATCHED="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/a5-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache_a4"     # built with 0006; 1.7B b8 kernel already there

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_MODULE_LOADING=EAGER
export MIRAGE_HOME="$PATCHED" PYTHONPATH="$PATCHED/python"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT" "$CACHE"
show() { grep -E "^RESULT|^\[Qwen|Error|error:|Traceback" || true; }

M17=(--model Qwen/Qwen3-1.7B --batch 8)
M8=(--model Qwen/Qwen3-8B --batch 1)
python "$REPO/e2e/a5_overhead.py" compile "${M17[@]}" --cache "$CACHE"
python "$REPO/e2e/a5_overhead.py" compile "${M8[@]}" --cache "$CACHE"

run() {  # name, then model args
    local name=$1; shift
    for mode in task drain; do
        echo "== $name $mode"
        MPK_YIELD_MODE=$mode timeout 1500 python "$REPO/e2e/a5_overhead.py" run "$@" \
            --cache "$CACHE" --csv "$OUT/a5_runs.csv" --out "$OUT/a5_${name}_$mode.json" 2>&1 | show \
            || echo "$name $mode FAILED"
    done
}
run 1.7B_b8 "${M17[@]}"
run 8B_b1 "${M8[@]}"
echo; echo "date: $(date)"
