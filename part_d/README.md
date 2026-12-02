# D1: pre-compiled urgent-request path

A small-batch MPK megakernel for urgent requests is compiled ahead of time and loaded next to the
background megakernel in the same process. Both kernels share the weight tensors and use separate KV
caches. On an urgent arrival the background kernel is yielded, the urgent kernel runs on the full GPU,
and the background kernel resumes from its checkpoint.

## Layout

| path | contents |
|---|---|
| `common/mpk_runner.py` | MPK wrapper: compile/load, launch, `yield_now()`, `resume()`, request reset |
| `common/qwen3_graph.py` | Qwen3 task graph (as in MPK's `tests/ci-tests/run_batch_perf.py`), KV cache as a parameter |
| `d1_urgent/urgent_path.py` | `compile` and `run` (checks T0–T6) |
| `d1_urgent/divergence_rate.py` | urgent output divergence: alone vs after a yield |
| `d1_urgent/diagnose_t4b.py` | background-to-urgent state leak checks |
| `env/job_*.sbatch` | Slurm jobs (A100) |
| `tests/run_d1_fake.py`, `tests/fake_mpk/` | CPU test against a fake MPK, with planted bugs |

## Requirements

- Patched MPK from `mpk/setup_mpk.sh` (default `~/mirage-a3`; override with `MPK_A3` / `MIRAGE_HOME`)
- conda env `mirage`, CUDA 12.8
- Qwen3-1.7B in the Hugging Face cache (jobs run with `HF_HUB_OFFLINE=1`):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
```

## Run (from `part_d/`)

```bash
mkdir -p results && sbatch env/job_d1.sbatch   # sanity, compile (~1 min/kernel, cached), T0-T6
sbatch env/job_rate.sbatch                      # divergence rate, alone vs after yield
```

Results go to `results/`, compiled kernels to `kernel_cache/` (both git-ignored).

## CPU test

```bash
python tests/run_d1_fake.py                 # RESULT: PASS
python tests/run_d1_fake.py A_shared_kv     # planted bug: RESULT: FAIL
```

Other planted bugs: `B_no_yield`, `C_no_resume`.

## Interface notes

- `MPKKernel.yield_now()` = `request_revocation()` + `wait()`; `MPKKernel.resume()` = `PersistentKernel.resume()`.
- `set_prompts()` calls `init_request_func()`. Without it, every launch after the first generates 0 tokens.
  It runs a small kernel, so call it only while no other persistent kernel is on the GPU.
- `--k-list` worker counts must split the 153,600-row LM head into 64-row shares (e.g. 16, 32, 48, 96).
  Other counts fault with "misaligned address".
- The batch-1 urgent kernel flips a near-tie token in ~2% of runs with or without a yield; compare
  urgent outputs by rate, not bit-exactly.
