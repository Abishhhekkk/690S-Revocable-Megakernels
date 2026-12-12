#!/bin/bash
# B5 timing test: does a release at a specific decode step (~300 ms = step ~80) change R=8 tokens?
# check the generated tokens are identical to an uninterrupted run.
# Needs an MPK tree with patches 0001-0005 applied (default ~/mirage-b5).
# Submit from the repo root:  mkdir -p logs && sbatch profiling/b5_timing_test.sbatch
#SBATCH --job-name=b5_timing_test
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
MPK_B5="${MPK_B5:-$HOME/mirage-b5}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
SEQ="${SEQ:-512}"
OUT="$REPO/results/b5-${SLURM_JOB_ID:-local}"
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

# Baselines (R=8); step 80 is roughly 300 ms after launch (about 3.9 ms/token)
one base1_R8   8 0 0 0   0
one base2_R8   8 0 0 0   0
one base3_R8   8 0 0 0   0
# One release of 8 workers held 20 ms, starting at different times (gap = ms after launch)
one t100_k8    8 1 8 100 20
one t200_k8    8 1 8 200 20
one t280_k8    8 1 8 280 20
one t300_k8    8 1 8 300 20
one t300b_k8   8 1 8 300 20      # repeat: is it deterministic?
one t300c_k8   8 1 8 300 20
one t320_k8    8 1 8 320 20
one t400_k8    8 1 8 400 20
# Same time, different size / hold
one t300_k16   8 1 16 300 20
one t300_k1    8 1 1  300 20
one t300_k8_2ms 8 1 8 300 2
one t300_k48   8 1 48 300 20
# Control: same GPU load but nothing released
one load0_R8   8 3 0 100 30 --urgent

echo; echo "--- is each run equal to SOME baseline output?"
bases=(); runs=()
for b in base1_R8 base2_R8 base3_R8; do [ -f "$OUT/$b/$b.json" ] && bases+=("$OUT/$b/$b"); done
for r in t100_k8 t200_k8 t280_k8 t300_k8 t300b_k8 t300c_k8 t320_k8 t400_k8 t300_k16 t300_k1 t300_k8_2ms t300_k48 load0_R8; do
  [ -f "$OUT/$r/$r.json" ] && runs+=("$OUT/$r/$r"); done
python "$TEST" membership "${bases[@]}" -- "${runs[@]}" || true
echo; echo "date: $(date)"
