#!/bin/bash
#SBATCH --job-name=b2_suite
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PY_ENV="${PY_ENV:-/work/pi_arunaj_umass_edu/abhijit/envs/mpk}"
PYTHON="$PY_ENV/bin/python"
BUILD="$REPO/build/a100"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.6
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

(cd "$REPO/tools" && "$PYTHON" test_checker.py)

cmake -S "$REPO" -B "$BUILD" -DCMAKE_CUDA_ARCHITECTURES=80 -DENABLE_TASK_LOG=ON
cmake --build "$BUILD" -j "${SLURM_CPUS_PER_TASK:-1}" --target toy_partial_yield toy_partial_yield_b2

"$PYTHON" "$REPO/tools/run_b2_suite.py" --build "$BUILD" --repeat 3 --out "$BUILD/b2_runs-${SLURM_JOB_ID:-local}"
