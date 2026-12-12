#!/bin/bash
# Copy our built MPK into the group share so teammates can use it without our $HOME:
#   built core mirage, the patched tree (all mpk/patches), the conda env, Qwen3-1.7B weights.
#   mkdir -p logs && sbatch mpk/share_mpk.sbatch
#SBATCH --job-name=c_share_mpk
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
SHARE="${SHARE:-/work/pi_arunaj_umass_edu/abhijit/mpk}"
SRC="${MIRAGE_SRC:-$HOME/mirage}"
ENV_SRC="${ENV_SRC:-$HOME/.conda/envs/mirage}"
MPK_BASE="${MPK_BASE:-ed771bda}"
echo "host: $(hostname)  date: $(date)  share: $SHARE"
[ -e "$SHARE" ] && { echo "$SHARE already exists; not overwriting" >&2; exit 1; }
module load conda/latest
eval "$(conda shell.bash hook)"
umask 0022
mkdir -p "$SHARE/hf_cache"

echo "== core mirage ($SRC)"
rsync -a "$SRC/" "$SHARE/mirage/"
git -C "$SHARE/mirage" worktree prune          # drop entries for our private worktrees

echo "== patched tree"
git -C "$SHARE/mirage" worktree add -q --detach "$SHARE/mirage-a3" "$MPK_BASE"
for p in "$REPO"/mpk/patches/*.patch; do
    echo "applying $(basename "$p")"
    git -C "$SHARE/mirage-a3" apply --index "$p"
done
for f in "$SHARE"/mirage/python/mirage/core.cpython-*.so "$SHARE/mirage/python/mirage/lib"; do
    ln -s "$f" "$SHARE/mirage-a3/python/mirage/$(basename "$f")"
done
ln -s "$SHARE/mirage/deps/cutlass/include" "$SHARE/mirage-a3/deps/cutlass/include"
ln -s "$SHARE/mirage/deps/cutlass/tools"   "$SHARE/mirage-a3/deps/cutlass/tools"
ln -s "$SHARE/mirage/deps/json/include"    "$SHARE/mirage-a3/deps/json/include"

echo "== conda env clone"
conda create -q -y --offline -p "$SHARE/envs/mirage" --clone "$ENV_SRC"
# the editable install pointed at our private checkout; point it at the shared patched tree
for f in "$SHARE"/envs/mirage/lib/python3.11/site-packages/__editable__.mirage_project-*.pth; do
    echo "$SHARE/mirage-a3/python" > "$f"
done

echo "== Qwen3-1.7B weights"
rsync -a "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B" "$SHARE/hf_cache/"

cat > "$SHARE/README.txt" <<EOF
Patched MPK for the Revocable Megakernels project (upstream $MPK_BASE + mpk/patches 0001-0006:
yield/resume, sm80 fix, profiler, task-boundary yield, partial yield, A4 task log).

    module load cuda/12.8 conda/latest
    conda activate $SHARE/envs/mirage
    export MIRAGE_HOME=$SHARE/mirage-a3 PYTHONPATH=$SHARE/mirage-a3/python
    export HF_HUB_CACHE=$SHARE/hf_cache HF_HUB_OFFLINE=1

Read-only for the group; copy mirage-a3 if you need to change it. Kernels compile into
whatever output dir you pass, so point that at your own space.
EOF

echo "== permissions + check"
chmod -R g+rX "$SHARE"
find "$SHARE" ! -perm -g+r ! -type l | head -5
conda activate "$SHARE/envs/mirage"
export MIRAGE_HOME="$SHARE/mirage-a3" PYTHONPATH="$SHARE/mirage-a3/python"
python -c "import mirage, mirage.core; from mirage.mpk import persistent_kernel as p; print('mirage from', mirage.__file__); print('task log API:', hasattr(p.PersistentKernel, 'enable_task_logging'))" || echo "import check FAILED"
du -sh "$SHARE"/* 2>/dev/null
echo "date: $(date)"
