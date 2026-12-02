#!/bin/bash
# Verify B2/B3/B4 on an A100: A2 toy run + checker, the B2 suite, and partial-yield
# release latency vs task length with every worker busy.
#   mkdir -p logs && sbatch scripts/b2_verify.sbatch
#SBATCH --job-name=b2_verify
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
PY_ENV="${PY_ENV:-/work/pi_arunaj_umass_edu/abhijit/envs/mpk}"
PYTHON="$PY_ENV/bin/python"
BUILD="$REPO/build/a100-verify"
OUT="$BUILD/runs-${SLURM_JOB_ID:-local}"

echo "host: $(hostname)  date: $(date)  commit: $(git -C "$REPO" rev-parse --short HEAD)"
module load cuda/12.6
module list 2>&1
"$PYTHON" --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUT"

if [ "${SWEEP_ONLY:-0}" != 1 ]; then
echo; echo "== checker unit tests"
(cd "$REPO/tools" && "$PYTHON" test_checker.py)

echo; echo "== build"
cmake -S "$REPO" -B "$BUILD" -DCMAKE_CUDA_ARCHITECTURES=80 -DENABLE_TASK_LOG=ON
cmake --build "$BUILD" -j "${SLURM_CPUS_PER_TASK:-1}"

echo; echo "== A2 toy megakernel + checker"
(cd "$OUT" && "$BUILD/toy_megakernel" | tail -n 15 && "$PYTHON" -I "$REPO/tools/checker.py" task_log.bin task_graph.json | tail -n 5)

echo; echo "== B2 suite"
"$PYTHON" "$REPO/tools/run_b2_suite.py" --build "$BUILD" --repeat 3 --out "$OUT/suite" || echo "SUITE FAILED"
fi

# Partial-yield release latency vs task length. The toy queue caps chains at 63, so at most
# 63 of 108 workers are busy: release 40 = idle workers only (mechanism floor), release 100 =
# 55 busy workers must first finish their current task (expect ~ one task length).
echo; echo "== release latency vs task length (63 chains x 32 layers)"
for spec in 300000:1 1000000:3 3000000:10 10000000:40; do
    cyc=${spec%%:*}; delay=${spec##*:}
    for K in 40 100; do
        for r in 1 2 3 4 5; do
            line=$( (cd "$OUT" && "$BUILD/toy_partial_yield" --mode partial --chains 63 --layers 32 \
                     --release "$K" --task-cycles "$cyc" --delay-ms "$delay" --prefix "sweep_${cyc}_${K}_$r") 2>&1 \
                   | grep -E "Partial yield:|ERROR|FAIL|must be" | head -1 ) || true
            echo "task_cycles=$cyc release=$K run=$r  ${line:-NO OUTPUT}"
        done
    done
done
echo; echo "date: $(date)"
