#!/bin/bash
# Urgent-output divergence rate, alone vs after yield (d1_urgent/divergence_rate.py),
# ~5-10 min. Needs compiled kernels. Submit from part_d/:  sbatch env/job_rate.sbatch
# Environment: conda env "mirage", CUDA 12.8, patched MPK at $MPK_A3 (default ~/mirage-a3).
#SBATCH --job-name=d1-rate
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/d1rate-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
CACHE="${CACHE:-$PWD/kernel_cache}"
K_LIST="${K_LIST:-16 32 48}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3"
export PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1          # model must already be in the HF cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p results "$CACHE"

echo "################ job ${SLURM_JOB_ID:-local} (restart #${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee results/d1_gpu.txt
python -c "import mirage, torch; print('mirage from', mirage.__file__); print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"

echo; echo "========== divergence rate: ALONE vs YIELD =========="
python d1_urgent/divergence_rate.py --model "$MODEL" --cache "$CACHE" --runs "${RUNS:-200}"
echo "################ done $(date)"
