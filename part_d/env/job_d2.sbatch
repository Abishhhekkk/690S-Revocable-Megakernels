#!/bin/bash
#SBATCH --job-name=d2-memory
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/d2-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
CACHE="${CACHE:-$PWD/kernel_cache_d2}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
OUTDIR="${OUTDIR:-results/d2}"
CFG=()
[ -n "${CONFIGS:-}" ] && CFG=(--configs $CONFIGS)
EMU=()
[ -n "${EMULATE:-}" ] && EMU=(--emulate-total-gib "$EMULATE")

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

echo "################ job ${SLURM_JOB_ID:-local} (restart #${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee results/d2_gpu.txt

echo; echo "========== CPU test (fake MPK) =========="
python tests/run_d2_fake.py | tail -n 1

echo; echo "========== compile (cached kernels are skipped) =========="
python d2_memory/measure_fit.py compile --model "$MODEL" --cache "$CACHE" "${CFG[@]}"

echo; echo "========== run =========="
python d2_memory/measure_fit.py run --model "$MODEL" --cache "$CACHE" --outdir "$OUTDIR" "${EMU[@]}" "${CFG[@]}"
echo "################ done $(date)"
