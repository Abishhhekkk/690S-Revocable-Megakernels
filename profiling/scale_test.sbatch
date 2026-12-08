#!/bin/bash
# Scale check of MPK yield/resume: Qwen3-8B, batch 32, 2k context, and yields
# during chunked prefill. Each config: uninterrupted reference + task-boundary
# yields (+ drain for comparison); outputs must be bit-identical.
# Needs ~/mirage-a3 (mpk/setup_mpk.sh). Submit from repo root:
#   mkdir -p logs && sbatch profiling/scale_test.sbatch
# 64G host memory: loading Qwen3-8B (16 GB bf16) plus torch needs headroom.
#SBATCH --job-name=a3_scale_test
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
OUT="$REPO/results/scale-${SLURM_JOB_ID:-local}"
TEST="$REPO/profiling/a3_yield_test.py"
PERF="$MPK_A3/tests/ci-tests/run_batch_perf.py"
M17=Qwen/Qwen3-1.7B
M8=Qwen/Qwen3-8B

echo "host: $(hostname)  date: $(date)"
module load cuda/12.8 conda/latest
source "$HOME/.cargo/env"
conda activate mirage
export PYTHONPATH="$MPK_A3/python"
module list 2>&1
which python && python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "mpk-a3 base: $(git -C "$MPK_A3" rev-parse --short HEAD) + mpk/patches"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"

# sm80 attention needs tokens/step x (q heads per kv head) <= 64:
# 1.7B (2 per kv) -> T <= 32, 8B (4 per kv) -> T <= 16.
one() {  # name model R T seq prompt yields gap_ms pause_ms mode
    local name=$1 model=$2 R=$3 T=$4 L=$5 PL=$6 Y=$7 G=$8 P=$9 M=${10} d="$OUT/$1"
    local X=""; [ "$Y" -gt 0 ] && X="--random-gap"
    mkdir -p "$d"
    echo; echo "===== $name ($model R=$R T=$T seq=$L prompt=$PL yields=$Y gap=${G}ms mode=$M)"
    ( cd "$d" && MPK_YIELD_MODE=$M python "$TEST" run "$d/$name" --yields "$Y" --gap-ms "$G" \
        --pause-ms "$P" --prompt-len "$PL" $X -- \
        "$PERF" --model "$model" --output-dir "$d/build" --max-num-batched-tokens "$T" \
        --max-num-batched-requests "$R" --max-seq-length "$L" --ignore-eos ) \
        > "$d/stdout.txt" 2> "$d/stderr.txt" \
        || { echo "FAILED (see $d/stderr.txt)"; grep -v '^\s' "$d/stderr.txt" | tail -n 8; return 0; }
    grep -E "total time|per-token latency" "$d/stdout.txt" || true
    grep -E '^\[a3\] \{' "$d/stdout.txt" | head -1 | python -c "
import json,sys; d=json.loads(sys.stdin.read()[5:])
print('  yields', d['yields_done'], '/', d['yields_requested'], ' '.join(f'{k}={d[k]:.3f}' for k in ('yield_ms_mean','yield_ms_p90','yield_ms_max') if k in d))" || true
}
cmp() { local ref=$1; shift; local a=(); for s in "$@"; do [ -f "$OUT/$s/$s.json" ] && a+=("$OUT/$s/$s"); done
        [ -f "$OUT/$ref/$ref.json" ] && python "$TEST" compare "$OUT/$ref/$ref" "${a[@]}" || echo "compare $ref: missing runs"; }

# 1. Qwen3-8B decode
one b8_R1        $M8  1  8 512  1  0  0  0 task
one t8_R1        $M8  1  8 512  1  50 20 2 task
one d8_R1        $M8  1  8 512  1  50 20 2 drain
one b8_R8        $M8  8  8 512  1  0  0  0 task
one t8_R8        $M8  8  8 512  1  50 20 2 task
# 2. Qwen3-1.7B batch 32
one b17_R32      $M17 32 32 512 1  0  0  0 task
one t17_R32      $M17 32 32 512 1  50 20 2 task
one d17_R32      $M17 32 32 512 1  50 20 2 drain
# 3. Qwen3-1.7B 2k context (yields spread over the whole decode)
one b17_L2k      $M17 1  8 2048 1  0  0  0 task
one t17_L2k      $M17 1  8 2048 1  50 120 2 task
# 4. yields during chunked prefill (2000-token prompt, short decode)
one b17_pf       $M17 1  32 2048 2000 0  0 0 task
one t17_pf       $M17 1  32 2048 2000 40 4 1 task
one d17_pf       $M17 1  32 2048 2000 40 4 1 drain
one b8_pf        $M8  1  16 2048 2000 0  0 0 task
one t8_pf        $M8  1  16 2048 2000 40 4 1 task
one d8_pf        $M8  1  16 2048 2000 40 4 1 drain

echo
cmp b8_R1 t8_R1 d8_R1 || true
cmp b8_R8 t8_R8 || true
cmp b17_R32 t17_R32 d17_R32 || true
cmp b17_L2k t17_L2k || true
cmp b17_pf t17_pf d17_pf || true
cmp b8_pf t8_pf d8_pf || true
echo; echo "date: $(date)"
