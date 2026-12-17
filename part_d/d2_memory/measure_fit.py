import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import torch
from common.mpk_runner import (GB, KernelCfg, MPKKernel, allocate_kv_cache,
                               check_patched_mpk, kernel_dir, load_shared)

BG_PROMPT = "."
URGENT_PROMPT = "The capital of France is"
DEFAULT_CONFIGS = ["8,1024,128", "16,1024,128", "32,1024,128",
                   "8,4096,128", "16,4096,128", "32,4096,128", "8,1024,4096"]


def bg_cfg(spec):
    v = [int(x) for x in spec.split(",")]
    b, s, p = v[:3]
    m = v[3] if len(v) > 3 else 0
    name = f"background_b{b}_s{s}_p{p}" + (f"_m{m}" if m else "")
    return KernelCfg(name, batch=b, batch_tokens=max(b, 8), max_seq=s, page_size=p, min_pages=m)


def urgent_cfgs(a):
    ur = KernelCfg(f"urgent_p{a.urgent_page}", batch=1, batch_tokens=8, max_seq=a.urgent_seq,
                   page_size=a.urgent_page, min_pages=0)
    variants = [KernelCfg(f"urgent_w{w}_p{a.urgent_page}", batch=1, batch_tokens=8,
                          max_seq=a.urgent_seq, page_size=a.urgent_page, min_pages=0,
                          num_workers=w, num_schedulers=4 * -(-w // 8)) for w in a.variants]
    return ur, variants


def kv_bytes(pool):
    return pool.numel() * pool.element_size()


def all_kernel_cfgs(a):
    ur, variants = urgent_cfgs(a)
    return [bg_cfg(c) for c in a.configs] + [ur] + variants


def cmd_compile(a):
    check_patched_mpk()
    for cfg in all_kernel_cfgs(a):
        if os.path.exists(os.path.join(kernel_dir(a.cache, cfg, a.model), "COMPILED_OK")):
            print(f"=== {cfg.name}: already compiled", flush=True)
            continue
        args = ["--kernel", cfg.name, "--model", a.model, "--cache", a.cache, "--configs", *a.configs,
                "--urgent-seq", str(a.urgent_seq), "--urgent-page", str(a.urgent_page),
                "--variants", *[str(v) for v in a.variants]]
        if a.inprocess:
            cmd_compile_one(parse(["compile-one"] + args))
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "compile-one"] + args).returncode
        if rc != 0:
            sys.exit(f"compile of {cfg.name} failed (exit {rc})")


def cmd_compile_one(a):
    cfg = next(c for c in all_kernel_cfgs(a) if c.name == a.kernel)
    out = kernel_dir(a.cache, cfg, a.model)
    tiny = KernelCfg("tiny", batch=1, batch_tokens=8, max_seq=128, page_size=128, min_pages=0)
    shared = load_shared(a.model, tiny)
    pool, kv = allocate_kv_cache(shared, cfg)
    k = MPKKernel(shared, cfg, kv)
    print(f"=== compiling {cfg.name} (pages={cfg.pages()}, workers={k.num_workers})", flush=True)
    k.compile(out)
    k.finalize()
    with open(os.path.join(out, "COMPILED_OK"), "w") as f:
        f.write(f"{k.timings['compile_s']:.1f}\n")
    print(f"    {k.timings['compile_s']:.1f} s", flush=True)


class Mem:
    def __init__(self, ballast_bytes):
        self.ballast = ballast_bytes
        self.rows = []

    def snap(self, stage):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        used = total - free - self.ballast
        row = dict(stage=stage, used_gb=used / GB, free_gb=free / GB,
                   torch_alloc_gb=(torch.cuda.memory_allocated() - self.ballast) / GB,
                   torch_reserved_gb=(torch.cuda.memory_reserved() - self.ballast) / GB)
        self.rows.append(row)
        print(f"[mem] {stage:38s} used={row['used_gb']:6.2f}  free={row['free_gb']:6.2f} GB", flush=True)
        return row

    def delta(self, stage):
        i = [r["stage"] for r in self.rows].index(stage)
        return self.rows[i]["used_gb"] - self.rows[i - 1]["used_gb"]


def cmd_one(a):
    cfg = bg_cfg(a.config)
    ur_cfg, variants = urgent_cfgs(a)
    R = dict(config=a.config, name=cfg.name, gpu=torch.cuda.get_device_name(0), fits=False,
             failed_stage=None, checks={})
    ballast = None
    free, total = torch.cuda.mem_get_info()
    if a.emulate_total_gib:
        extra = total - int(a.emulate_total_gib * GB)
        if extra > 0:
            ballast = torch.empty(extra, dtype=torch.uint8, device="cuda")
    R["device_total_gb"] = (total - (ballast.numel() if ballast is not None else 0)) / GB
    m = Mem(ballast.numel() if ballast is not None else 0)
    stage = "context"
    try:
        m.snap(stage)
        stage = "weights + background KV"
        shared = load_shared(a.model, cfg)
        m.snap(stage)
        R["background_kv_gb"] = kv_bytes(shared.model.model.kv_pool) / GB
        R["weights_gb"] = sum(p.numel() * p.element_size() for p in shared.model.parameters()) / GB
        R["lm_head_and_rope_gb"] = (shared.lm_head_weight.numel() * 2 + sum(
            t.numel() * t.element_size() for t in shared.position_embeddings)) / GB

        stage = "background kernel loaded"
        bg = MPKKernel(shared, cfg).load(kernel_dir(a.cache, cfg, a.model))
        m.snap(stage)
        stage = "background first launch"
        bg.set_prompts([BG_PROMPT]); bg.run()
        bg_warm = bg.outputs()
        m.snap(stage)

        stage = "urgent KV"
        ur_pool, ur_kv = allocate_kv_cache(shared, ur_cfg)
        R["urgent_kv_gb"] = kv_bytes(ur_pool) / GB
        m.snap(stage)
        stage = "urgent kernel loaded"
        ur = MPKKernel(shared, ur_cfg, ur_kv).load(kernel_dir(a.cache, ur_cfg, a.model))
        m.snap(stage)
        stage = "urgent first launch"
        ur.set_prompts([URGENT_PROMPT]); ur.run()
        m.snap(stage)

        resident = []
        for v in variants:
            stage = f"{v.name} loaded"
            pool, kv = allocate_kv_cache(shared, v)
            k = MPKKernel(shared, v, kv).load(kernel_dir(a.cache, v, a.model))
            k.set_prompts([URGENT_PROMPT]); k.run()
            resident.append((k, kv, pool))
            m.snap(stage)
        R["fits"] = True
        stage = "checks"

        bg.set_prompts([BG_PROMPT]); t_bg = bg.run()
        bg_ref = bg.outputs()
        got = [len(o) for o in bg_ref]
        R["checks"]["background_full_output"] = got == bg.expected_tokens()
        R["checks"]["background_deterministic"] = bg_ref == bg_warm
        R["checks"]["urgent_full_output"] = [len(o) for o in ur.outputs()] == ur.expected_tokens()
        steps = max(got)
        R["background_run_ms"] = t_bg
        R["background_step_ms"] = t_bg / max(1, steps)

        bg.set_prompts([BG_PROMPT])
        ur.set_prompts([URGENT_PROMPT])
        bg.launch()
        time.sleep(0.4 * t_bg / 1000)
        yielded, y_ms = bg.yield_now()
        if yielded:
            ur.run()
            ur.set_prompts([URGENT_PROMPT])
            bg.resume()
        bg.wait()
        R["checks"]["yield_cycle"] = bool(yielded)
        R["checks"]["background_identical_after_yield"] = bg.outputs() == bg_ref
        R["yield_ms"] = y_ms
        m.snap("after checks")

        R["runtime_gb"] = dict(background=m.delta("background kernel loaded") + m.delta("background first launch"),
                               urgent=m.delta("urgent kernel loaded") + m.delta("urgent first launch"))
        for v in variants:
            R["runtime_gb"][v.name] = m.delta(f"{v.name} loaded") - kv_bytes(
                [p for k, kv, p in resident if k.cfg.name == v.name][0]) / GB
        for k, _, _ in resident:
            k.finalize()
        ur.finalize(); bg.finalize()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" not in str(e).lower() and not isinstance(e, torch.cuda.OutOfMemoryError):
            raise
        R["fits"] = False
        R["failed_stage"] = stage
        R["error"] = str(e).splitlines()[0][:300]
        print(f"OUT OF MEMORY at stage '{stage}'", flush=True)
    R["mem"] = m.rows
    R["peak_used_gb"] = max(r["used_gb"] for r in m.rows)
    R["min_free_gb"] = min(r["free_gb"] for r in m.rows)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, cfg.name + ".json"), "w") as f:
        json.dump(R, f, indent=2)


def cmd_run(a):
    check_patched_mpk()
    rows = []
    for c in a.configs:
        name = bg_cfg(c).name
        print(f"\n################ {name}", flush=True)
        args = ["--config", c, "--model", a.model, "--cache", a.cache, "--outdir", a.outdir,
                "--urgent-seq", str(a.urgent_seq), "--urgent-page", str(a.urgent_page),
                "--variants", *[str(v) for v in a.variants]]
        if a.emulate_total_gib:
            args += ["--emulate-total-gib", str(a.emulate_total_gib)]
        if a.inprocess:
            cmd_one(parse(["one"] + args))
        else:
            rc = subprocess.run([sys.executable, os.path.abspath(__file__), "one"] + args).returncode
            if rc != 0:
                rows.append(dict(name=name, crashed=rc))
                continue
        rows.append(json.load(open(os.path.join(a.outdir, name + ".json"))))

    print("\n" + "=" * 118)
    print(f"{'background config':28s} {'fits':5s} {'peak GB':>8s} {'free GB':>8s} {'bg KV':>7s} "
          f"{'urg KV':>7s} {'rt bg':>6s} {'rt urg':>6s} {'step ms':>8s} {'yield ms':>9s}  checks")
    for r in rows:
        if "crashed" in r:
            print(f"{r['name']:28s} CRASHED (exit {r['crashed']})")
            continue
        if not r["fits"]:
            print(f"{r['name']:28s} {'NO':5s} OOM at '{r['failed_stage']}'")
            continue
        ok = all(r["checks"].values())
        rt = r["runtime_gb"]
        print(f"{r['name']:28s} {'yes':5s} {r['peak_used_gb']:8.2f} {r['min_free_gb']:8.2f} "
              f"{r['background_kv_gb']:7.3f} {r['urgent_kv_gb']:7.3f} {rt['background']:6.2f} "
              f"{rt['urgent']:6.2f} {r['background_step_ms']:8.2f} {r['yield_ms']:9.3f}  "
              f"{'all pass' if ok else [k for k, v in r['checks'].items() if not v]}")
    out = os.path.join(a.outdir, "summary.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {out}")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "compile-one", "run", "one"])
    ap.add_argument("--kernel", default=None, help="compile-one: kernel name")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cache", default="kernel_cache_d2")
    ap.add_argument("--outdir", default="results/d2")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="background configs as batch,max_seq,page_size[,min_pages]")
    ap.add_argument("--config", default=None, help="one: a single background config")
    ap.add_argument("--urgent-seq", type=int, default=64)
    ap.add_argument("--urgent-page", type=int, default=128)
    ap.add_argument("--variants", type=int, nargs="*", default=[16, 32, 48],
                    help="resident partial-yield urgent kernels (worker counts)")
    ap.add_argument("--emulate-total-gib", type=float, default=0.0)
    ap.add_argument("--inprocess", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main():
    a = parse()
    {"compile": cmd_compile, "compile-one": cmd_compile_one, "run": cmd_run,
     "one": cmd_one}[a.cmd](a)


if __name__ == "__main__":
    main()
