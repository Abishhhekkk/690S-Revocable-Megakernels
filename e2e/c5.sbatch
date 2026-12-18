#!/bin/bash
#SBATCH --job-name=c_c5_baselines
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PATCHED="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/c5-${SLURM_JOB_ID:-local}"
C17="$REPO/results/kernel_cache_a4"
C8="$REPO/results/kernel_cache_8b_a4"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_MODULE_LOADING=EAGER MPK_YIELD_MODE=task
export MIRAGE_HOME="$PATCHED" PYTHONPATH="$PATCHED/python"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT" "$C17" "$C8"
show() { grep -E "^RESULT|^trial|^background|alone|^\[(prio|split)\]|Error|error:|Traceback" || true; }

suite() {
    local tag=$1 cache=$2; shift 2
    echo "===== $tag"
    python "$REPO/e2e/partial_yield.py" compile --cache "$cache" "$@"
    timeout 3600 python "$REPO/e2e/partial_yield.py" run --cache "$cache" --trials 10 "$@" \
        --out "$OUT/policies_$tag.json" 2>&1 | show || echo "$tag policies FAILED"
    python "$REPO/e2e/baselines.py" compile --cache "$cache" "$@"
    for mode in prio split; do
        timeout 1500 python "$REPO/e2e/baselines.py" "$mode" --cache "$cache" --trials 10 "$@" \
            --out "$OUT/${mode}_$tag.json" 2>&1 | show || echo "$tag $mode FAILED"
    done
}

suite 1.7B "$C17" --model Qwen/Qwen3-1.7B
suite 8B "$C8" --model Qwen/Qwen3-8B --bg-seq 1024
echo; echo "date: $(date)"
