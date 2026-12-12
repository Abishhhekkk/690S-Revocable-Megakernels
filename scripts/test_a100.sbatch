#!/bin/bash
#SBATCH --job-name=toy_mk_test
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PY_ENV="${PY_ENV:-/work/pi_arunaj_umass_edu/abhijit/envs/mpk}"
PYTHON="$PY_ENV/bin/python"
BUILD="$REPO/build/a100"
RUN="$BUILD/run-${SLURM_JOB_ID:-local}"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.6
module list 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PYTHON" --version

(cd "$REPO/tools" && "$PYTHON" test_checker.py)

cmake -S "$REPO" -B "$BUILD" -DCMAKE_CUDA_ARCHITECTURES=80 -DENABLE_TASK_LOG=ON
cmake --build "$BUILD" -j "${SLURM_CPUS_PER_TASK:-1}"

mkdir -p "$RUN"
cd "$RUN"
"$BUILD/toy_megakernel"

"$PYTHON" -I "$REPO/tools/checker.py" task_log.bin task_graph.json
