#!/bin/bash
# Partial yield on MPK (patch 0005): compile, then correctness + urgent-on-freed-SMs run.
#   mkdir -p logs && sbatch e2e/partial_yield.sbatch
#SBATCH --job-name=c_partial_yield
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
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/partial-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache_py2"    # separate: these kernels include patch 0005 (v2)

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3" PYTHONPATH="$MPK_A3/python" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT" "$CACHE"

# Sweep: release K background workers, urgent kernel with W workers (+ ceil(W/8) scheduler
# SMs) on the freed SMs.
for kw in ${SWEEP:-24:20 32:24 48:40}; do
    K=${kw%%:*}; W=${kw##*:}
    python "$REPO/e2e/partial_yield.py" compile --cache "$CACHE" --urgent-workers "$W"
    echo "== release $K, urgent $W workers"
    timeout 1200 python "$REPO/e2e/partial_yield.py" run --cache "$CACHE" --release "$K" \
        --urgent-workers "$W" --trials "${TRIALS:-10}" --out "$OUT/partial_r${K}_w${W}.json" \
        2>&1 | grep -E "^RESULT|^trial|alone|Error|error:|Traceback|WARNING" \
        || echo "RUN FAILED: release $K"
done

# No-yield overhead: background alone with partial yield compiled in, switched off vs on.
for rep in 1 2; do
    for py in 0 1; do
        MPK_PARTIAL_YIELD=$py python "$REPO/e2e/partial_yield.py" bench --cache "$CACHE" \
            --trials 10 --out "$OUT/bench_py${py}_${rep}.json" 2>&1 | grep -E "^RESULT|Error|Traceback" \
            || echo "BENCH FAILED: py=$py"
    done
done
echo; echo "date: $(date)"
