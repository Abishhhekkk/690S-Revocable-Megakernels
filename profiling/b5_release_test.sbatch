#!/bin/bash
# B5 validation on A100: release worker SMs of a running MPK decode, rejoin them, and
# check the generated tokens are identical to an uninterrupted run.
# Needs an MPK tree with patches 0001-0005 applied (default ~/mirage-b5).
# Submit from the repo root:  mkdir -p logs && sbatch profiling/b5_release_test.sbatch
#SBATCH --job-name=b5_release_test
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

# R=1: two references, then release cycles with growing k, with and without urgent work
one base1_R1    1 0  0  0   0
one base2_R1    1 0  0  0   0
one rel1_R1     1 5  8  250 20
one rel50_R1    1 50 8  20  2  --random-gap
one relmax_R1   1 20 64 50  5  --random-gap      # asks for more than can be released: gets the max
one urgent_R1   1 3  16 100 30 --urgent   # burst = 100 matmuls (4096^3 fp16); ms/matmul scales with SMs freed
one once_R1     1 1  8  250 20           # diagnostic: exactly one release+rejoin
# R=8
one base1_R8    8 0  0  0   0
one rel50_R8    8 50 8  20  2  --random-gap
one urgent_R8   8 3  16 100 30 --urgent
one once_R8     8 1  8  250 20           # diagnostic: exactly one release+rejoin
one rel1_R8     8 1  1  250 20           # diagnostic: release a single worker
# R=8 token mismatch hunt: is the baseline reproducible, and what makes it differ?
one base2_R8    8 0  0  0   0            # second baseline
one base3_R8    8 0  0  0   0            # third baseline
one base4_R8    8 0  0  0   0
one base5_R8    8 0  0  0   0
one base6_R8    8 0  0  0   0
one base7_R8    8 0  0  0   0
one base8_R8    8 0  0  0   0
one urgent0_R1  1 3  0  100 30 --urgent   # control: same matmul burst, NO release (k=0)
one urgent8_R1  1 3  8  100 30 --urgent   # 8 workers freed  -> expect ~2x the ms/matmul of k=16
one urgent48_R1 1 3  48 100 30 --urgent   # max freed (48)   -> expect ~1/3 of k=16
one c2_R8       8 2  8  250 20           # 2 cycles, 8 workers
one c5_R8       8 5  8  250 20           # 5 cycles, 8 workers
one k16_R8      8 1  16 250 20           # 1 cycle, 16 workers, short pause
one many1_R8    8 50 1  20  2  --random-gap   # 50 cycles, 1 worker

echo
cmpgrp() { local ref=$1; shift; local args=()
        for s in "$@"; do [ -f "$OUT/$s/$s.json" ] && args+=("$OUT/$s/$s"); done
        if [ -f "$OUT/$ref/$ref.json" ]; then python "$TEST" compare "$OUT/$ref/$ref" "${args[@]}" || true
        else echo "reference run $ref missing"; fi; }
cmpgrp base1_R1 base2_R1 rel1_R1 rel50_R1 relmax_R1 urgent_R1 once_R1 urgent0_R1 urgent8_R1 urgent48_R1
echo; echo "--- R=8: is every release run equal to SOME baseline output?"
bases=(); runs=()
for b in base1_R8 base2_R8 base3_R8 base4_R8 base5_R8 base6_R8 base7_R8 base8_R8; do [ -f "$OUT/$b/$b.json" ] && bases+=("$OUT/$b/$b"); done
for r in rel50_R8 urgent_R8 once_R8 rel1_R8 c2_R8 c5_R8 k16_R8 many1_R8; do [ -f "$OUT/$r/$r.json" ] && runs+=("$OUT/$r/$r"); done
python "$TEST" membership "${bases[@]}" -- "${runs[@]}" || true
echo; echo "--- single-baseline comparison (R=8 baseline is not reproducible, so FAIL here alone proves nothing)"
cmpgrp base1_R8 base2_R8 base3_R8 rel50_R8 urgent_R8 once_R8 rel1_R8 c2_R8 c5_R8 k16_R8 many1_R8
echo; echo "--- freed SMs vs matmul speed (ms per 4096^3 fp16 matmul during the pause)"
for r in urgent0_R1 urgent8_R1 urgent_R1 urgent48_R1; do
  [ -f "$OUT/$r/$r.json" ] && python3 -c "import json,sys; j=json.load(open(sys.argv[1])); e=[x['ms_per_matmul'] for x in j['events'] if 'ms_per_matmul' in x]; print(sys.argv[2], 'k=%s'%j['k'], 'ms/matmul per cycle:', [round(x,2) for x in e])" "$OUT/$r/$r.json" "$r"
done
echo; echo "date: $(date)"
