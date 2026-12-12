#!/bin/bash
# B5 per-task trace test (patch 0006): run the B1 checker on real start/end/worker records of release runs.
# check the generated tokens are identical to an uninterrupted run.
# Needs an MPK tree with patches 0001-0005 applied (default ~/mirage-b5).
# Submit from the repo root:  mkdir -p logs && sbatch profiling/b5_release_test.sbatch
#SBATCH --job-name=b5_trace_test
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
MPK_B5="${MPK_B5:-$HOME/mirage-b5}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
SEQ="${SEQ:-512}"
OUT="${OUT_BASE:-/work/pi_arunaj_umass_edu/ghareesh_umass_edu/b5-results}/b5-${SLURM_JOB_ID:-local}"   # traces are big: keep them off $HOME
TEST="$REPO/profiling/b5_release_test.py"
PERF="$MPK_B5/tests/ci-tests/run_batch_perf.py"

echo "host: $(hostname)  date: $(date)"
module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
CONDA_ENV="${CONDA_ENV:-mirage}"      # e.g. CONDA_ENV=/work/pi_arunaj_umass_edu/abhijit/envs/mpk
conda activate "$CONDA_ENV"
export PYTHONPATH="$MPK_B5/python"
which python && python --version
python -c "import mirage; print('mirage from', mirage.__file__)"
grep -q "release_workers" "$MPK_B5/python/mirage/mpk/persistent_kernel.py" \
  || { echo "MPK tree $MPK_B5 does not have patch 0005 (release_workers missing)"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "mpk base: $(git -C "$MPK_B5" rev-parse --short HEAD) (+ patches)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"

one() {  # name R cycles k gap_ms pause_ms [extra flags]
    local name=$1 R=$2 C=$3 K=$4 G=$5 P=$6 X=${7:-} d="$OUT/$1"
    local T=$(( R > 8 ? R : 8 ))
    mkdir -p "$d"
    echo; echo "===== $name (R=$R cycles=$C k=$K gap=${G}ms pause=${P}ms $X)"
    ( cd "$d" && python "$TEST" run "$d/$name" --cycles "$C" --k "$K" --gap-ms "$G" \
        --pause-ms "$P" $X -- \
        "$PERF" --model "$MODEL" --output-dir "$d/build" --max-num-batched-tokens "$T" \
        --max-num-batched-requests "$R" --max-seq-length "$SEQ" --ignore-eos ) \
        > "$d/stdout.txt" 2> "$d/stderr.txt" \
        || { echo "FAILED (see $d/stderr.txt)"; grep -v '^\s' "$d/stderr.txt" | tail -n 8; return 0; }
    grep -E "total time|per-token latency" "$d/stdout.txt" || true
    grep -E "^\[b5\] \{" "$d/stdout.txt" | head -1 || true
}

grep -q "task_trace" "$MPK_B5/python/mirage/mpk/persistent_kernel.py" \
  || { echo "MPK tree $MPK_B5 does not have patch 0006 (task_trace missing)"; exit 2; }
export MPK_TASK_TRACE="${MPK_TASK_TRACE:-30000000}"     # records (56 bytes each) per run

# R=8 baselines with tracing (the first one is the checker's reference graph)
one trbase1_R8  8 0  0  0   0
one trbase2_R8  8 0  0  0   0
# the combination that changed tokens before: >=8 workers released around decode step 80
one tr300_k8    8 1  8  300 20
one tr300b_k8   8 1  8  300 20
one tr300_k16   8 1  16 300 20
one tr300_k48   8 1  48 300 20
# controls that were token-identical
one tr100_k8    8 1  8  100 20
one tr300_k1    8 1  1  300 20
# many overlapping release/rejoin cycles
one tr50_R8     8 50 8  20  2 --random-gap
# R=1
one trbase_R1   1 0  0  0   0
one tr50_R1     1 50 8  20  2 --random-gap

echo; echo "===== B1 checker on the traces (exactly-once over the whole run; B1 pass on steps 40..130)"
for set in "R8:trbase1_R8:tr300_k8 tr300b_k8 tr300_k16 tr300_k48 tr100_k8 tr300_k1 tr50_R8 trbase2_R8" "R1:trbase_R1:tr50_R1"; do
  tag=${set%%:*}; rest=${set#*:}; ref=${rest%%:*}; runs=${rest#*:}
  args=(); for r in $runs; do [ -f "$OUT/$r/$r.trace.npy" ] && args+=("$OUT/$r/$r.trace.npy"); done
  echo; echo "--- $tag (reference $ref)"
  if [ -f "$OUT/$ref/$ref.trace.npy" ]; then
    python "$REPO/tools/mpk_trace_to_b1.py" --window 40 130 --ref "$OUT/$ref/$ref.trace.npy" "${args[@]}" || true
  else echo "reference trace $ref missing (see $OUT/$ref/stderr.txt)"; fi
done
echo; echo "--- tokens: is each traced run equal to SOME traced baseline output?"
bases=(); runs=()
for b in trbase1_R8 trbase2_R8; do [ -f "$OUT/$b/$b.json" ] && bases+=("$OUT/$b/$b"); done
for r in tr300_k8 tr300b_k8 tr300_k16 tr300_k48 tr100_k8 tr300_k1 tr50_R8; do [ -f "$OUT/$r/$r.json" ] && runs+=("$OUT/$r/$r"); done
python "$TEST" membership "${bases[@]}" -- "${runs[@]}" || true
echo; echo "date: $(date)"
