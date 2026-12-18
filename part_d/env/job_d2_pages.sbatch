#!/bin/bash
#SBATCH --job-name=d2-pages
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/d2pages-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
CACHE="${CACHE:-$PWD/kernel_cache_d2}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
CONFIGS="${CONFIGS:-1,1024,128,8 1,1024,128,16 1,1024,128,32 1,1024,128,64 8,128,128,32}"

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3"
export PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p results "$CACHE"

echo "################ job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo; echo "========== compile (cached kernels are skipped) =========="
python d2_memory/measure_fit.py compile --model "$MODEL" --cache "$CACHE" --configs $CONFIGS --variants

echo; echo "========== page check =========="
python d2_memory/page_check.py --model "$MODEL" --cache "$CACHE" --configs $CONFIGS --runs "${RUNS:-10}"
echo "################ done $(date)"
