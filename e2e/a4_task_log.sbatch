#!/bin/bash
# A4 repeated-yield robustness with the per-task log (patch 0006), Qwen3-1.7B b8 s512:
# 50 random yields x 3 trials in task-boundary and drain mode, checked against a no-yield
# control; then a short partial-yield regression (patch 0005 still works on top of 0006)
# and the background-alone time.
#   mkdir -p logs && sbatch e2e/a4_task_log.sbatch
#SBATCH --job-name=c_a4_tasklog
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PATCHED="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/a4-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache_a4"     # RuntimeConfig changed in 0006: fresh kernels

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
show() { grep -E "^RESULT|^\[(task|drain)\]|^trial|^background|alone|Error|error:|Traceback" || true; }

python "$REPO/e2e/partial_yield.py" compile --cache "$CACHE"      # background, urgent, urgent_w40

for mode in task drain; do
    echo "== A4 task log, yield mode $mode"
    MPK_YIELD_MODE=$mode timeout 1800 python "$REPO/e2e/a4_task_log.py" run --cache "$CACHE" \
        --yields "${YIELDS:-50}" --trials "${TRIALS:-3}" --log-dir "$OUT/logs" \
        --out "$OUT/a4_$mode.json" 2>&1 | show || echo "a4 $mode FAILED"
done

echo "== partial yield regression (0005 on top of 0006)"
MPK_YIELD_MODE=task timeout 1200 python "$REPO/e2e/partial_yield.py" run --cache "$CACHE" \
    --trials 3 --out "$OUT/partial_regression.json" 2>&1 | show || echo "partial FAILED"
echo; echo "date: $(date)"
