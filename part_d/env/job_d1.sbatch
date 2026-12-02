#!/bin/bash
# D1 on one A100. Submit from part_d/:  mkdir -p results && sbatch env/job_d1.sbatch
# Stages: 0 sanity (run_batch_perf.py on the patched MPK), 1 compile (cached kernels are
# skipped, so a requeued job resumes), 2 checks T0-T6.
# Environment: conda env "mirage", CUDA 12.8, patched MPK at $MPK_A3 (default ~/mirage-a3).
# 40 GB card only: sbatch --constraint=a100-40g env/job_d1.sbatch
#SBATCH --job-name=d1-urgent
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/d1-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MPK_A3="${MPK_A3:-$HOME/mirage-a3}"
CACHE="${CACHE:-$PWD/kernel_cache}"
K_LIST="${K_LIST:-16 32 48}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
BG_BATCHES="${BG_BATCHES:-8}"   # e.g. "1 8": batch 1 is deterministic, so T4a is a full bit-exact check

module load cuda/12.8 conda/latest
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env" || true
eval "$(conda shell.bash hook)"
conda activate mirage
export MIRAGE_HOME="$MPK_A3"
export PYTHONPATH="$MPK_A3/python"
export HF_HUB_OFFLINE=1          # model must already be in the HF cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p results "$CACHE"

echo "################ job ${SLURM_JOB_ID:-local} (restart #${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee results/d1_gpu.txt
python -c "import mirage, torch; print('mirage from', mirage.__file__); print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"

echo; echo "========== stage 0: sanity (MPK's own Qwen3 benchmark, 128 tokens) =========="
if [ -f "$CACHE/sanity/SANITY_OK" ]; then
  echo "already passed earlier, skipping"
else
  mkdir -p "$CACHE/sanity"
  ( cd "$CACHE/sanity" && python "$MPK_A3/tests/ci-tests/run_batch_perf.py" --model "$MODEL" \
      --output-dir "$CACHE/sanity/build" --max-num-batched-tokens 8 \
      --max-num-batched-requests 1 --max-seq-length 128 --ignore-eos ) 2>&1 | tee results/d1_sanity.txt
  grep -q "MPK Batch Perf" results/d1_sanity.txt || { echo "SANITY FAILED: MPK itself does not run. See results/d1_sanity.txt"; exit 1; }
  touch "$CACHE/sanity/SANITY_OK"
  echo "SANITY OK"
fi

echo; echo "========== CPU test (fake MPK, planted bugs must fail) =========="
python tests/run_d1_fake.py | tail -n 3
for m in A_shared_kv B_no_yield C_no_resume; do
  if python tests/run_d1_fake.py "$m" > /dev/null 2>&1; then echo "planted bug $m NOT caught"; else echo "planted bug $m caught"; fi
done

for B in $BG_BATCHES; do
echo; echo "========== stage 1: D1 compile, background batch $B (cached kernels are skipped) =========="
python d1_urgent/urgent_path.py compile --model "$MODEL" --cache "$CACHE" --k-list $K_LIST --bg-batch "$B"

echo; echo "========== stage 2: D1 run, background batch $B =========="
python d1_urgent/urgent_path.py run --model "$MODEL" --cache "$CACHE" --k-list $K_LIST --bg-batch "$B" \
    --trials "${TRIALS:-10}" --yields-per-trial "${YIELDS:-4}" --out "results/d1_run_bg$B.json"
done
echo "################ done $(date)"
