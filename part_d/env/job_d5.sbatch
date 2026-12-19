#!/bin/bash
#SBATCH --job-name=d5-eval
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/d5-%j.out

# Live-loop evaluation: wait / preempt / partial / slack under Poisson and bursty urgent arrivals.
# Runs whose JSON already exists are skipped, so a requeued or resubmitted job continues where it stopped.
# As an array job, task i runs seed i. STRICT=1 exits non-zero if any run fails (used as a gate).
# env/submit_d5.sh queues the smoke gate and both sweeps.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a6}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
case "$MODEL" in
  *8B) BG_BATCH="${BG_BATCH:-1}"; COSTS="${COSTS:-d3_policy/costs_8b_measured.json}"; DEADLINE="${DEADLINE:-250}"
       WORKERS="${WORKERS:-32}" ;;
  *)   BG_BATCH="${BG_BATCH:-8}"; COSTS="${COSTS:-d3_policy/costs_1.7b_measured.json}"; DEADLINE="${DEADLINE:-100}"
       WORKERS="${WORKERS:-16,32}" ;;
esac
SEQ="${SEQ:-512}"
BG_PROMPT="${BG_PROMPT:-32}"
POLICIES="${POLICIES:-wait preempt partial slack}"
RATES="${RATES:-0.25 0.5 1 2}"
SEEDS="${SEEDS:-${SLURM_ARRAY_TASK_ID:-0 1 2}}"
DURATION="${DURATION:-60}"
OUT="${OUT:-results/d5_$(basename "$MODEL")}"
STRICT="${STRICT:-0}"
CACHE="${CACHE:-$PWD/../results/kernel_cache_d5}"
E2E=../e2e/run_e2e.py

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3" PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$OUT" "$CACHE"
python -c "import mirage.mpk.persistent_kernel as p, sys; sys.exit(0 if hasattr(p.PersistentKernel, 'partial_yield') else 1)" \
  || { echo "MPK at $MPK_A3 has no partial yield (patch 0005). Build a current tree with mpk/setup_mpk.sh <dest> and set MPK_A3."; exit 1; }

echo "################ job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:--} (restart #${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
echo "model=$MODEL bg_batch=$BG_BATCH seq=$SEQ deadline=${DEADLINE}ms rates=[$RATES] seeds=[$SEEDS] duration=${DURATION}s mpk=$MPK_A3"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

COMMON=(--model "$MODEL" --bg-batch "$BG_BATCH" --bg-seq "$SEQ" --bg-prompt "$BG_PROMPT" --cache "$CACHE"
        --partial-workers "$WORKERS" --costs "$COSTS" --deadline-ms "$DEADLINE" --duration "$DURATION")

echo "========== compile (cached kernels are skipped)"
python "$E2E" compile "${COMMON[@]}" > "$OUT/compile_${SLURM_JOB_ID:-local}.log" 2>&1 \
  || { echo "compile failed"; tail -20 "$OUT/compile_${SLURM_JOB_ID:-local}.log"; exit 1; }

FAILED=0 DONE=0 SKIPPED=0
one() {
  local pol=$1 cfg=$2 rate=$3 seed=$4 tag="${1}_${2}_r${3}_s${4}" extra=()
  [ "$rate" != "-" ] && extra=(--urgent-rate "$rate")
  if python -c "import json,sys; json.load(open(sys.argv[1]))['urgent']" "$OUT/$tag.json" 2>/dev/null; then
    SKIPPED=$((SKIPPED + 1)); return 0
  fi
  rm -f "$OUT/$tag.json"
  if timeout -k 30 900 python "$E2E" run "${COMMON[@]}" --policy "$pol" --config "$cfg" --seed "$seed" "${extra[@]}" \
      --out "$OUT/$tag.json.tmp" > "$OUT/$tag.log" 2>&1 && [ -s "$OUT/$tag.json.tmp" ]; then
    mv "$OUT/$tag.json.tmp" "$OUT/$tag.json"; DONE=$((DONE + 1))
  else
    echo "[$tag] FAILED (status $?), log: $OUT/$tag.log"; tail -3 "$OUT/$tag.log" | sed "s/^/[$tag]   /"
    rm -f "$OUT/$tag.json.tmp"; FAILED=$((FAILED + 1))
  fi
  grep -E "^RESULT" "$OUT/$tag.log" | sed "s/^/[$tag] /" || true
}

for seed in $SEEDS; do
  for pol in $POLICIES; do
    echo "========== seed $seed policy $pol"
    for r in $RATES; do one "$pol" poisson "$r" "$seed"; done
    one "$pol" bursty - "$seed"
  done
done

echo "========== analysis (all runs in $OUT so far)"
python d5_eval/analyze.py "$OUT" | tee "$OUT/summary.txt" || true
echo "################ done $(date): $DONE run, $SKIPPED already done, $FAILED failed"
[ "$STRICT" = 1 ] && [ "$FAILED" -gt 0 ] && exit 1
exit 0
