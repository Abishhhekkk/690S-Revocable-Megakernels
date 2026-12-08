#!/bin/bash
# C: end-to-end urgent-request experiment (Qwen3-1.7B, one A100).
#   mkdir -p logs && sbatch e2e/e2e.sbatch                    # smoke: each policy, 10 s, 1 urgent/s
#   mkdir -p logs && sbatch --export=ALL,MODE=full e2e/e2e.sbatch
#SBATCH --job-name=c_e2e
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
MODE="${MODE:-smoke}"
OUT="$REPO/results/e2e-${SLURM_JOB_ID:-local}"
CACHE="$REPO/results/kernel_cache"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)  mode: $MODE"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3" PYTHONPATH="$MPK_A3/python" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT" "$CACHE"

python "$REPO/e2e/run_e2e.py" compile --cache "$CACHE"

one() {  # policy rate duration seed
    local p=$1 r=$2 d=$3 s=$4 m=task
    [ "$p" = drain ] && m=drain
    MPK_YIELD_MODE=$m python "$REPO/e2e/run_e2e.py" run --cache "$CACHE" --policy "$p" \
        --urgent-rate "$r" --duration "$d" --seed "$s" --out "$OUT/${p}_r${r}_s${s}.json" \
        2>&1 | grep -E "^RESULT|background batch alone|Error|error:|Traceback" || echo "FAILED: $p rate $r"
}

if [ "$MODE" = smoke ]; then
    for p in preempt drain wait; do one "$p" 1 10 0; done
else
    one preempt 0 60 0                                    # background alone
    for r in 0.25 0.5 1 2; do
        for p in preempt drain wait; do one "$p" "$r" 60 0; done
    done
fi
echo; echo "date: $(date)"
