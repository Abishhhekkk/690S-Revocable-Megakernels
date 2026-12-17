# MPK changes

Our changes to [MPK](https://github.com/mirage-project/mirage), kept as patches against upstream commit `ed771bda` and applied in order:

1. yield and resume
2. sm80 paged-attention fix
3. profiler fix
4. task-boundary yield
5. partial yield
6. per-task execution log
7. fix for the paged-attention page index offset (requests with 4 or more KV pages read request 0's pages)

## Setup

You need a built checkout of upstream mirage at `~/mirage` (`pip install -e .` in the `mirage` conda env). Building it is heavy, so run that in a job. Then:

```bash
mpk/setup_mpk.sh                    # patched tree at ~/mirage-a3, reuses the build
export PYTHONPATH=~/mirage-a3/python MIRAGE_HOME=~/mirage-a3
```

The patches only touch headers and Python, so nothing needs rebuilding.

A ready-to-use copy with the conda env and Qwen3-1.7B weights is at `/work/pi_arunaj_umass_edu/abhijit/mpk` (see its README.txt). `mpk/share_mpk.sbatch` creates it.
