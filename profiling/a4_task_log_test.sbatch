#!/bin/bash
# A4 exactly-once check on A100: no task lost/duplicated across yields (Qwen3-1.7B MPK).
# MPK tree = team repo branch A5 (has A3 yield/resume + A4 task logger), default ~/mirage-a4.
# Prepare it once with: profiling/setup_a4_tree.sh     Submit: mkdir -p logs && sbatch profiling/a4_task_log_test.sbatch
#SBATCH --job-name=a4_task_log
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
MPK="${MPK_A4:-$HOME/mirage-a4}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
SEQ="${SEQ:-512}"
OUT="$REPO/results/a4-${SLURM_JOB_ID:-local}"
TEST="$REPO/profiling/a4_task_log_test.py"
CHECK="$REPO/tools/check_mpk_task_log.py"
B1="$REPO/tools/mpk_log_to_b1.py"        # runs the B1 checker (tools/checker.py) on the logs
PERF="$MPK/tests/ci-tests/run_batch_perf.py"

echo "host: $(hostname)  date: $(date)"
module load cuda/12.8 conda/latest
source "$HOME/.cargo/env"
conda activate mirage
export PYTHONPATH="$MPK/python"
python -c "import mirage; print('mirage from', mirage.__file__)"
grep -q "enable_task_logging" "$MPK/python/mirage/mpk/persistent_kernel.py" || { echo "no A4 logger in $MPK"; exit 2; }
nvidia-smi --query-gpu=name --format=csv,noheader
echo "mpk: $(git -C "$MPK" rev-parse --short HEAD)"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
mkdir -p "$OUT"

one() {  # name R yields gap_ms [flags]
    local name=$1 R=$2 Y=$3 G=$4 X=${5:-} d="$OUT/$1"; local T=$(( R > 8 ? R : 8 ))
    mkdir -p "$d"; echo; echo "===== $name (R=$R yields=$Y gap=${G}ms $X)"
    ( cd "$d" && python "$TEST" run "$d/$name" --yields "$Y" --gap-ms "$G" $X -- \
        "$PERF" --model "$MODEL" --output-dir "$d/build" --max-num-batched-tokens "$T" \
        --max-num-batched-requests "$R" --max-seq-length "$SEQ" --ignore-eos ) \
        > "$d/stdout.txt" 2> "$d/stderr.txt" \
        || { echo "FAILED (see $d/stderr.txt)"; grep -v '^\s' "$d/stderr.txt" | tail -n 8; return 0; }
    grep -E "^\[a4\]" "$d/stdout.txt" || true
}

one ref_R1   1 0  0
one ref2_R1  1 0  0                      # a second reference: counts must be reproducible
one y5_R1    1 5  250
one y50_R1   1 50 20 --random-gap
one ref_R8   8 0  0
one y50_R8   8 50 20 --random-gap

echo
for g in R1:ref_R1:ref2_R1,y5_R1,y50_R1 R8:ref_R8:y50_R8; do
    IFS=: read -r tag ref runs <<< "$g"; IFS=, read -ra rs <<< "$runs"
    echo "--- $tag"; csvs=(); toks=()
    for r in "${rs[@]}"; do [ -f "$OUT/$r/$r.csv" ] && { csvs+=("$OUT/$r/$r.csv"); toks+=("$OUT/$r/$r"); }; done
    python "$CHECK" --ref "$OUT/$ref/$ref.csv" "${csvs[@]}" || true
    python "$B1" --ref "$OUT/$ref/$ref.csv" "${csvs[@]}" --out "$OUT/b1-$tag" || true
    python "$TEST" compare "$OUT/$ref/$ref" "${toks[@]}" || true
done
echo; echo "date: $(date)"
