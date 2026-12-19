#!/bin/bash
#SBATCH --job-name=d5-check
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/d5check-%j.out

# Background-output check: the original serving loop vs the D5 loop without and with the partial-yield kernels loaded.
# Same node, same seeds, policies wait and preempt. Runs whose JSON exists are skipped.
# Compares against the original serving loop (e2e/run_e2e.py at commit 19627381), extracted to ../e2e/run_e2e_c6.py.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a6}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
case "$MODEL" in
  *8B) BG_BATCH="${BG_BATCH:-1}"; RATE="${RATE:-0.5}"; WORKERS="${WORKERS:-32}" ;;
  *)   BG_BATCH="${BG_BATCH:-8}"; RATE="${RATE:-2}";   WORKERS="${WORKERS:-16,32}" ;;
esac
SEEDS="${SEEDS:-0 1 2}"
DURATION="${DURATION:-60}"
OUT="${OUT:-results/d5check_$(basename "$MODEL")}"
CACHE="${CACHE:-$PWD/../results/kernel_cache_d5}"

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3" PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_YIELD_MODE=task CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
[ -f ../e2e/run_e2e_c6.py ] || { git -C .. show 19627381:e2e/run_e2e.py > ../e2e/run_e2e_c6.py.tmp && mv ../e2e/run_e2e_c6.py.tmp ../e2e/run_e2e_c6.py; } || { echo "cannot extract the original run_e2e.py"; exit 1; }
mkdir -p "$OUT"/c6 "$OUT"/d5_nokernels "$OUT"/d5_kernels "$CACHE"

echo "################ job ${SLURM_JOB_ID:-local} (restart #${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
echo "model=$MODEL bg_batch=$BG_BATCH rate=$RATE seeds=[$SEEDS] duration=${DURATION}s"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

BASE=(--model "$MODEL" --bg-batch "$BG_BATCH" --bg-seq 512 --bg-prompt 32 --cache "$CACHE" --duration "$DURATION" --urgent-rate "$RATE")
echo "========== compile (cached kernels are skipped)"
python ../e2e/run_e2e.py compile "${BASE[@]}" --partial-workers "$WORKERS" > "$OUT/compile.log" 2>&1 \
  || { echo "compile failed"; tail -20 "$OUT/compile.log"; exit 1; }

one() {
  local variant=$1 pol=$2 seed=$3; shift 3
  local f="$OUT/$variant/${pol}_s${seed}"
  python -c "import json,sys; json.load(open(sys.argv[1]))['bg']" "$f.json" 2>/dev/null && return 0
  if timeout -k 30 900 python "$@" --policy "$pol" --seed "$seed" --out "$f.json.tmp" > "$f.log" 2>&1 && [ -s "$f.json.tmp" ]; then
    mv "$f.json.tmp" "$f.json"
    python -c "import json,sys; R=json.load(open(sys.argv[1])); b=R['bg']; print(f\"[{sys.argv[2]}] background identical {b['batches_identical']}/{b['batches_done']}\")" "$f.json" "$variant $pol s$seed"
  else
    echo "[$variant $pol s$seed] FAILED, log: $f.log"; tail -3 "$f.log"; rm -f "$f.json.tmp"
  fi
}

for seed in $SEEDS; do
  for pol in wait preempt; do
    one c6           "$pol" "$seed" ../e2e/run_e2e_c6.py run "${BASE[@]}"
    one d5_nokernels "$pol" "$seed" ../e2e/run_e2e.py run "${BASE[@]}" --partial-workers ""
    one d5_kernels   "$pol" "$seed" ../e2e/run_e2e.py run "${BASE[@]}" --partial-workers "$WORKERS"
  done
done

echo "========== background batches identical, summed over seeds"
python - "$OUT" <<'PY'
import glob, json, os, sys
for v in ("c6", "d5_nokernels", "d5_kernels"):
    for pol in ("wait", "preempt"):
        ok = n = runs = 0
        for p in glob.glob(os.path.join(sys.argv[1], v, f"{pol}_s*.json")):
            b = json.load(open(p))["bg"]; ok += b["batches_identical"]; n += b["batches_done"]; runs += 1
        print(f"{v:14s} {pol:8s} {ok:4d}/{n:<4d} identical  ({runs} seeds)")
PY
echo "################ done $(date)"
