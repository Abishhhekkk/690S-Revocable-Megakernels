#!/bin/bash
# C no-megakernel baseline on Qwen3-1.7B (same workload as partial_yield / baselines):
# HF transformers eager and compiled (CUDA graphs), plus MPK (patched) background alone
# on the same GPU for a same-node comparison.
#   mkdir -p logs && sbatch e2e/hf_baseline.sbatch
#SBATCH --job-name=c_hf_baseline
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PATCHED="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/hf_baseline-${SLURM_JOB_ID:-local}"

echo "host: $(hostname)  date: $(date)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT"

for mode in compiled eager; do
    python "$REPO/e2e/hf_baseline.py" --mode "$mode" --model Qwen/Qwen3-1.7B --bg-seq 512 \
        --out "$OUT/hf_$mode.json" 2>&1 | grep -E "^RESULT|^\[|Error|Traceback" || echo "hf $mode FAILED"
done
echo "== MPK (patched) background alone, same node"
MIRAGE_HOME="$PATCHED" PYTHONPATH="$PATCHED/python" \
    python "$REPO/e2e/partial_yield.py" bench --cache "$REPO/results/kernel_cache_py2" --trials 10 \
    --out "$OUT/mpk_bench.json" 2>&1 | grep "^RESULT" || echo "mpk bench FAILED"
echo; echo "date: $(date)"
