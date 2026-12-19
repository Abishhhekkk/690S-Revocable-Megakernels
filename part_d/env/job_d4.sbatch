#!/bin/bash
#SBATCH --job-name=d4-prior-work
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=results/d4-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
SEQ="${SEQ:-512}"
TRIALS="${TRIALS:-10}"
KP_TRIALS="${KP_TRIALS:-5}"
MODES="${MODES:-kill storm timeslice killproc mps}"
OUT="results/d4-${SLURM_JOB_ID:-local}"
CACHE="${CACHE:-$PWD/../results/kernel_cache_d4}"
ARGS=(--model "$MODEL" --bg-seq "$SEQ" --cache "$CACHE")

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3" PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$OUT" "$CACHE"
show() { grep -E "^RESULT|^\[(kill|storm|timeslice|killproc)|alone|HANG|Error|error:|Traceback" "$1" || true; }
run() { local m=$1; shift; timeout -k 30 3000 python d4_baselines/prior_work.py "$@" > "$OUT/$m.log" 2>&1 || echo "$m exited with status $?"; show "$OUT/$m.log"; }

echo "################ job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)  model=$MODEL seq=$SEQ"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

echo; echo "========== CPU test (fake MPK) =========="
python tests/run_d4_fake.py | tail -n 1

echo; echo "========== compile =========="
python d4_baselines/prior_work.py compile "${ARGS[@]}"

for m in $MODES; do
  case $m in
    kill)      echo; echo "========== kill and restart (in process, stopped by yield)"
               run kill kill "${ARGS[@]}" --trials "$TRIALS" --out "$OUT/kill.json" ;;
    storm)     echo; echo "========== repeated arrivals: kill-restart vs yield-resume"
               run storm storm "${ARGS[@]}" --out "$OUT/storm.json" ;;
    timeslice) echo; echo "========== time-slicing, two processes"
               run timeslice timeslice "${ARGS[@]}" --trials "$TRIALS" --out "$OUT/timeslice.json" ;;
    killproc)  echo; echo "========== kill and restart (process)"
               run killproc killproc "${ARGS[@]}" --trials "$KP_TRIALS" --out "$OUT/killproc.json" ;;
    mps)       echo; echo "========== time-slicing, two processes, MPS"
               export CUDA_MPS_PIPE_DIRECTORY="${TMPDIR:-/tmp}/mps-pipe-${SLURM_JOB_ID:-$$}" CUDA_MPS_LOG_DIRECTORY="${TMPDIR:-/tmp}/mps-log-${SLURM_JOB_ID:-$$}"
               mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
               if nvidia-cuda-mps-control -d; then
                 run timeslice_mps timeslice "${ARGS[@]}" --trials "$TRIALS" --mps --out "$OUT/timeslice_mps.json"
                 echo quit | nvidia-cuda-mps-control || true
               else
                 echo "MPS daemon could not be started; skipped"
               fi
               unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY ;;
  esac
done
echo; echo "################ done $(date)"
