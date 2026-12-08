#!/bin/bash
# C scale run on Qwen3-8B: partial yield (P1-P3) + full yield (F), priority stream, static
# split, stock vs patched, and the HF no-megakernel baseline on the same GPU.
# sm80 attention: 8B has 4 q heads per kv head -> batch tokens <= 16 (we use 8).
#   mkdir -p logs && sbatch e2e/scale8b.sbatch
#SBATCH --job-name=c_scale8b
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
STOCK="${MPK_STOCK:-$HOME/mirage-stock}"
OUT="$REPO/results/scale8b-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache_8b"
CACHE_STOCK="$REPO/results/kernel_cache_8b_stock"
M=Qwen/Qwen3-8B
SEQ="${SEQ:-1024}"
ARGS=(--model "$M" --bg-seq "$SEQ")

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo none)"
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
show() { grep -E "^RESULT|^\[(prio|split)\]|^trial|^background|^urgent|alone|Error|error:|Traceback" || true; }

export MIRAGE_HOME="$PATCHED" PYTHONPATH="$PATCHED/python"
echo "== compile (patched)"
python "$REPO/e2e/partial_yield.py" compile "${ARGS[@]}" --cache "$CACHE"
python "$REPO/e2e/baselines.py" compile "${ARGS[@]}" --cache "$CACHE"

echo "== partial yield (release 48, urgent 40 workers) + full yield"
timeout 3600 python "$REPO/e2e/partial_yield.py" run "${ARGS[@]}" --cache "$CACHE" \
    --trials "${TRIALS:-10}" --out "$OUT/partial_r48_u40.json" 2>&1 | show || echo "partial yield FAILED"
for mode in prio split; do
    echo "== $mode"
    timeout 2400 python "$REPO/e2e/baselines.py" "$mode" "${ARGS[@]}" --cache "$CACHE" \
        --trials "${TRIALS:-10}" --out "$OUT/$mode.json" 2>&1 | show || echo "$mode FAILED"
done

echo "== stock vs patched (background alone)"
MIRAGE_HOME="$STOCK" PYTHONPATH="$STOCK/python" \
    python "$REPO/e2e/partial_yield.py" compile --bg-only "${ARGS[@]}" --cache "$CACHE_STOCK"
for rep in 1 2; do
    MIRAGE_HOME="$STOCK" PYTHONPATH="$STOCK/python" \
        python "$REPO/e2e/partial_yield.py" bench "${ARGS[@]}" --cache "$CACHE_STOCK" --trials 5 \
        --out "$OUT/bench_stock_$rep.json" 2>&1 | sed -n 's/^RESULT/RESULT stock  /p'
    python "$REPO/e2e/partial_yield.py" bench "${ARGS[@]}" --cache "$CACHE" --trials 5 \
        --out "$OUT/bench_patched_$rep.json" 2>&1 | sed -n 's/^RESULT/RESULT patched/p'
done

echo "== HF transformers, no megakernel"
for mode in compiled eager; do
    python "$REPO/e2e/hf_baseline.py" --mode "$mode" "${ARGS[@]}" --trials 3 \
        --out "$OUT/hf_$mode.json" 2>&1 | show || echo "hf $mode FAILED"
done
echo; echo "date: $(date)"
