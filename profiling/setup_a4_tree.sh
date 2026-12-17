#!/bin/bash
# Build the A4/A5 MPK tree (team repo branch A5) the same way mpk/setup_mpk.sh does:
# a checkout that reuses the compiled core and deps of an already-built ~/mirage.
#   profiling/setup_a4_tree.sh [DEST]     default DEST=~/mirage-a4
set -euo pipefail
TEAM="${TEAM_REPO:-https://github.com/Abishhhekkk/690S-Revocable-Megakernels.git}"
BRANCH="${BRANCH:-A5}"
MIRAGE_SRC="${MIRAGE_SRC:-$HOME/mirage}"
DEST="${1:-$HOME/mirage-a4}"
[ -e "$DEST" ] && { echo "$DEST exists" >&2; exit 1; }
ls "$MIRAGE_SRC"/python/mirage/core.cpython-*.so >/dev/null 2>&1 || { echo "$MIRAGE_SRC not built" >&2; exit 1; }
git clone -q -b "$BRANCH" --single-branch "$TEAM" "$DEST"
for f in "$MIRAGE_SRC"/python/mirage/core.cpython-*.so "$MIRAGE_SRC/python/mirage/lib"; do
    ln -s "$f" "$DEST/python/mirage/$(basename "$f")"
done
ln -sfn "$MIRAGE_SRC/deps/cutlass/include" "$DEST/deps/cutlass/include"
ln -sfn "$MIRAGE_SRC/deps/cutlass/tools"   "$DEST/deps/cutlass/tools"
ln -sfn "$MIRAGE_SRC/deps/json/include"    "$DEST/deps/json/include"
echo "done: $DEST @ $(git -C "$DEST" rev-parse --short HEAD)"
