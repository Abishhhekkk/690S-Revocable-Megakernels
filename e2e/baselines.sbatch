#!/bin/bash
# C baselines: priority stream, static split, and stock MPK vs our patched MPK (no yield).
#   mkdir -p logs && sbatch e2e/baselines.sbatch
#SBATCH --job-name=c_baselines
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PATCHED="${MPK_A3:-$HOME/mirage-a3}"
STOCK="${MPK_STOCK:-$HOME/mirage-stock}"     # upstream ed771bda + 0002 (sm80 attention fix) only
OUT="$REPO/results/baselines-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache_py2"
CACHE_STOCK="$REPO/results/kernel_cache_stock"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT" "$CACHE" "$CACHE_STOCK"
show() { grep -E "^RESULT|^\[(prio|split)\]|Error|error:|Traceback" || true; }

# patched tree: priority stream + static split
export MIRAGE_HOME="$PATCHED" PYTHONPATH="$PATCHED/python"
python "$REPO/e2e/baselines.py" compile --cache "$CACHE"
for mode in prio split; do
    echo "== $mode"
    timeout 1200 python "$REPO/e2e/baselines.py" "$mode" --cache "$CACHE" \
        --trials "${TRIALS:-10}" --out "$OUT/$mode.json" 2>&1 | show
done

# stock vs patched, background alone, interleaved
MIRAGE_HOME="$STOCK" PYTHONPATH="$STOCK/python" \
    python "$REPO/e2e/partial_yield.py" compile --bg-only --cache "$CACHE_STOCK"
echo "== stock vs patched (background alone)"
for rep in 1 2 3; do
    MIRAGE_HOME="$STOCK" PYTHONPATH="$STOCK/python" \
        python "$REPO/e2e/partial_yield.py" bench --cache "$CACHE_STOCK" --trials 10 \
        --out "$OUT/bench_stock_$rep.json" 2>&1 | sed -n 's/^RESULT/RESULT stock  /p'
    python "$REPO/e2e/partial_yield.py" bench --cache "$CACHE" --trials 10 \
        --out "$OUT/bench_patched_$rep.json" 2>&1 | sed -n 's/^RESULT/RESULT patched/p'
done
echo; echo "date: $(date)"
