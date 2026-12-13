#!/bin/bash
#SBATCH --job-name=c_b5_divergence
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
MPK_B5="${MPK_B5:-$HOME/mirage-b5}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
OUT="$REPO/results/b5div-${SLURM_JOB_ID:-local}"
NBASE="${NBASE:-20}"
PERF="$MPK_B5/tests/ci-tests/run_batch_perf.py"

echo "host: $(hostname)  date: $(date)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$MPK_B5/python" MIRAGE_HOME="$MPK_B5"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT"
git -C "$REPO" show origin/b5-partial-yield:profiling/b5_release_test.py > "$OUT/b5_release_test.py"
TEST="$OUT/b5_release_test.py"

one() {
    local name=$1 C=$2 K=$3 G=$4 P=$5 d="$OUT/$1"
    mkdir -p "$d"
    ( cd "$d" && python "$TEST" run "$d/$name" --cycles "$C" --k "$K" --gap-ms "$G" --pause-ms "$P" -- \
        "$PERF" --model "$MODEL" --output-dir "$d/build" --max-num-batched-tokens 8 \
        --max-num-batched-requests 8 --max-seq-length 512 --ignore-eos ) \
        > "$d/stdout.txt" 2> "$d/stderr.txt" || echo "$name FAILED"
    rm -rf "$d/build"
    echo "$name: $(grep -oE '"cycles_done": [0-9]+' "$d/stdout.txt" | head -1)"
}

for i in $(seq -w 1 "$NBASE"); do one "base$i" 0 0 0 0; done
for i in 1 2 3; do one "k16_$i" 1 16 300 20; one "k8_$i" 1 8 300 20; done
one k48_1 1 48 300 20

python "$REPO/profiling/b5_divergence.py" "$OUT" --model "$MODEL"
echo "date: $(date)"
