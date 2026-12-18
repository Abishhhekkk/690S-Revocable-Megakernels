#!/bin/bash
#SBATCH --job-name=d3-costs
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/d3costs-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a6}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
case "$MODEL" in
  *8B) BG_BATCH="${BG_BATCH:-1}"; BASE="${BASE:-d3_policy/costs_8b.json}" ;;
  *)   BG_BATCH="${BG_BATCH:-8}"; BASE="${BASE:-d3_policy/costs_1.7b.json}" ;;
esac
SEQ="${SEQ:-512}"
BG_PROMPT="${BG_PROMPT:-32}"
TRIALS="${TRIALS:-30}"
SIZES="${SIZES:-16:18 32:36 40:48}"
PROMPTS="${PROMPTS:-8 56}"
OUT="results/d3costs-${SLURM_JOB_ID:-local}"
CACHE="${CACHE:-$PWD/../results/kernel_cache_d3_a6}"
PY=../e2e/partial_yield.py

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
show() { grep -E "^RESULT|alone|WARNING|Error|error:|Traceback" "$1" || true; }

echo "################ job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "model=$MODEL bg_batch=$BG_BATCH seq=$SEQ bg_prompt=$BG_PROMPT trials=$TRIALS mpk=$MPK_A3"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

COMMON=(--model "$MODEL" --bg-batch "$BG_BATCH" --bg-seq "$SEQ" --bg-prompt "$BG_PROMPT" --cache "$CACHE")

one() {
  local w=$1 r=$2 p=$3 tag="py_w$1_r$2_p$3"
  echo; echo "========== urgent $w workers, release $r, urgent prompt $p"
  python "$PY" compile "${COMMON[@]}" --urgent-workers "$w" > "$OUT/$tag.compile.log" 2>&1 \
    || { echo "compile failed"; tail -5 "$OUT/$tag.compile.log"; return 0; }
  timeout -k 30 3000 python "$PY" run "${COMMON[@]}" --urgent-workers "$w" --release "$r" \
    --urgent-prompt "$p" --trials "$TRIALS" --out "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1 \
    || echo "$tag exited with status $?"
  show "$OUT/$tag.log"
}

for s in $SIZES; do one "${s%%:*}" "${s##*:}" 24; done
last="${SIZES##* }"
for p in $PROMPTS; do one "${last%%:*}" "${last##*:}" "$p"; done

echo; echo "========== fit cost table"
python d3_policy/fit_costs.py "$OUT" --base "$BASE" --out "$OUT/costs_measured.json"
echo; echo "################ done $(date)"
