"""Build, compile, load, run, yield and resume an MPK Qwen3 megakernel.

Requires the patched MPK tree (mpk/setup_mpk.sh, default ~/mirage-a3; override with
MIRAGE_HOME). Uses request_revocation(), wait(), checkpoint_available and resume().
The task graph is defined in common/qwen3_graph.py.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

import torch

MIRAGE_HOME = os.path.expanduser(os.environ.get("MIRAGE_HOME", "~/mirage-a3"))
if not os.path.isdir(os.path.join(MIRAGE_HOME, "demo", "qwen3")):
    raise RuntimeError(f"MIRAGE_HOME={MIRAGE_HOME} is not an MPK checkout. Run mpk/setup_mpk.sh "
                       f"or export MIRAGE_HOME=<path>.")
sys.path.insert(0, os.path.join(MIRAGE_HOME, "python"))       # patched mirage first
sys.path.insert(0, os.path.join(MIRAGE_HOME, "demo", "qwen3"))  # for models.modeling_qwen3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mirage as mi  # noqa: E402
from models.modeling_qwen3 import Qwen3ForCausalLM  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from common.qwen3_graph import build_qwen3_graph  # noqa: E402

PADDED_VOCAB = 153600
PAGE_SIZE = 4096          # as in run_batch_perf.py
GB = 1024 ** 3


def mem(tag=""):
    """GPU memory snapshot in GB (what PyTorch holds + what the driver says is used)."""
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    d = dict(tag=tag, allocated_gb=torch.cuda.memory_allocated() / GB,
             reserved_gb=torch.cuda.memory_reserved() / GB,
             device_used_gb=(total - free) / GB, device_total_gb=total / GB)
    print(f"[mem] {tag:45s} alloc={d['allocated_gb']:6.2f}  reserved={d['reserved_gb']:6.2f}  "
          f"device_used={d['device_used_gb']:6.2f} / {d['device_total_gb']:.1f} GB", flush=True)
    return d


def check_patched_mpk():
    """True if the loaded mirage has the yield/resume API."""
    ok = all(hasattr(mi.PersistentKernel, n) for n in ("request_revocation", "resume"))
    print(f"[mpk] mirage from {os.path.dirname(mi.__file__)}  yield API: {'yes' if ok else 'NO'}  "
          f"MPK_YIELD_MODE={os.environ.get('MPK_YIELD_MODE', '(default: task-boundary)')}")
    return ok


@dataclass
class KernelCfg:
    name: str                       # "background" / "urgent" / "urgent_k32" ...
    batch: int                      # max_num_batched_requests
    batch_tokens: int               # max_num_batched_tokens
    max_seq: int                    # max_seq_length
    num_workers: int = 0            # 0 -> MPK default for this GPU (96 on A100)
    num_schedulers: int = 0         # 0 -> MPK default (48 on A100)
    ignore_eos: bool = True         # always decode to max_seq: fixed length, fair timing

    def pages(self):
        # same rule as run_batch_perf.py
        return max(16, self.batch * -(-self.max_seq // PAGE_SIZE))


def kernel_dir(cache, cfg: KernelCfg, model_name):
    """Cache directory for a compiled kernel. Keyed by everything baked in at compile time,
    so changing the model, batch, tokens, length or worker count never reuses a stale kernel."""
    tag = (f"{cfg.name}__{model_name.split('/')[-1]}_b{cfg.batch}_t{cfg.batch_tokens}"
           f"_s{cfg.max_seq}_w{cfg.num_workers}_k{cfg.num_schedulers}")
    return os.path.join(cache, tag)


@dataclass
class Shared:
    """Loaded ONCE per process and shared by every kernel in it."""
    model: object
    tokenizer: object
    lm_head_weight: torch.Tensor
    position_embeddings: tuple
    model_name: str
    timings: dict = field(default_factory=dict)


def load_shared(model_name="Qwen/Qwen3-1.7B", bg_cfg: KernelCfg = None) -> Shared:
    """Load the weights once. The model object also allocates the BACKGROUND KV cache
    (model.model.kv_cache), sized for bg_cfg."""
    torch.set_default_dtype(torch.bfloat16)
    torch.cuda.set_device(0)
    t0 = time.time()
    with torch.device("cuda"):
        model = Qwen3ForCausalLM.from_pretrained(
            model_name, 1, max_num_pages=bg_cfg.pages(), page_size=PAGE_SIZE).to("cuda")
    tok = AutoTokenizer.from_pretrained(model_name)
    h = model.config.hidden_size
    lm_head = torch.cat((model.lm_head.weight,
                         torch.zeros(PADDED_VOCAB - model.config.vocab_size, h, device="cuda")), 0)
    pos = model.model.rotary_emb(torch.arange(32768, device="cuda").unsqueeze(0))
    return Shared(model, tok, lm_head, pos, model_name, dict(load_model_s=time.time() - t0))


def allocate_kv_cache(shared: Shared, cfg: KernelCfg):
    """A NEW KV pool, separate from the background one. Same layout as Qwen3Model.__init__."""
    m = shared.model.model
    c = shared.model.config
    entry = (c.num_key_value_heads, c.head_dim)
    pool, views = m.kv_plan.allocate_pool(
        {g.spec_name: [("k", entry, torch.bfloat16), ("v", entry, torch.bfloat16)]
         for g in m.kv_plan.groups}, max_num_pages=cfg.pages())
    (gid,) = {g.group_id for g in m.kv_plan.groups}
    return pool, (views[gid]["k"], views[gid]["v"])


class MPKKernel:
    """One megakernel with its own bookkeeping tensors and KV cache, sharing weights."""

    def __init__(self, shared: Shared, cfg: KernelCfg, kv=None):
        self.shared, self.cfg = shared, cfg
        self.kv = kv if kv is not None else shared.model.model.kv_cache
        B, T, S = cfg.batch, cfg.batch_tokens, cfg.max_seq
        dev = "cuda"
        self.tokens = torch.zeros((B, S), dtype=torch.long, device=dev)
        self.step = torch.zeros((B,), dtype=torch.int32, device=dev)
        self.prompt_lengths = torch.zeros((B,), dtype=torch.int32, device=dev)
        self.input_tokens = torch.zeros((T, 1), dtype=torch.long, device=dev)
        self.output_tokens = torch.zeros((T, 1), dtype=torch.long, device=dev)
        self.meta = {
            "step": self.step, "tokens": self.tokens,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "num_new_tokens": torch.ones((B,), dtype=torch.int32, device=dev),
            "prompt_lengths": self.prompt_lengths,
            "qo_indptr_buffer": torch.empty(B + 1, dtype=torch.int32, device=dev),
            "paged_kv_indptr_buffer": torch.empty(B + 1, dtype=torch.int32, device=dev),
            "paged_kv_indices_buffer": torch.empty(cfg.pages(), dtype=torch.int32, device=dev),
            "paged_kv_last_page_len_buffer": torch.empty(B, dtype=torch.int32, device=dev),
        }
        nw, ns = mi.get_configurations_from_gpu(0)
        self.num_workers = cfg.num_workers or nw
        self.num_schedulers = cfg.num_schedulers or ns
        self.mpk = None
        self.timings = {}

    # -- build ---------------------------------------------------------------------------
    def _create(self):
        a, sh = self.cfg, self.shared
        self.mpk = mi.PersistentKernel(
            mode="offline", world_size=1, mpi_rank=0,
            num_workers=self.num_workers, num_local_schedulers=self.num_schedulers,
            num_remote_schedulers=0, max_seq_length=a.max_seq,
            max_num_batched_requests=a.batch, max_num_batched_tokens=a.batch_tokens,
            max_num_pages=a.pages(), page_size=PAGE_SIZE,
            eos_token_id=-1 if a.ignore_eos else sh.model.config.eos_token_id,
            meta_tensors=self.meta, profiler_tensor=None, trace_name="",
            spec_decode_config=None, use_cutlass_kernel=True)
        build_qwen3_graph(self.mpk, sh.model, self.kv, sh.lm_head_weight,
                          sh.position_embeddings, self.input_tokens, self.output_tokens)

    def compile(self, out_dir):
        """SLOW (minutes). Do this ahead of time; the result is saved in out_dir."""
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        self._create()
        self.mpk.compile(output_dir=out_dir)
        self.timings["compile_s"] = time.time() - t0
        return self

    def load(self, out_dir):
        """FAST. Load a kernel compiled earlier with compile(out_dir)."""
        t0 = time.time()
        self._create()
        self.mpk.load_mpk_kernel(output_dir=out_dir)
        self.timings["load_s"] = time.time() - t0
        return self

    # -- prompts / outputs ----------------------------------------------------------------
    def set_prompts(self, prompts, chat=False):
        """Fill the prompt rows (prompts[r % len]) and reset decode progress.
        chat=False tokenizes the raw text, as run_batch_perf.py does."""
        tok = self.shared.tokenizer
        self.tokens.zero_()
        lens = []
        for r in range(self.cfg.batch):
            text = prompts[r % len(prompts)]
            if chat:
                text = tok.apply_chat_template(
                    [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            ids = tok([text]).input_ids[0][: self.cfg.max_seq // 2]
            self.tokens[r, : len(ids)] = torch.tensor(ids, device="cuda")
            lens.append(len(ids))
        self.prompt_lengths.copy_(torch.tensor(lens, dtype=torch.int32))
        self.step.zero_()
        self.reset_requests()
        return lens

    def reset_requests(self):
        """Reset MPK's request state so the next launch serves the requests again.

        Offline MPK tracks served requests in next_request_id, which only
        init_request_resources() resets (once, at load). Without this call every launch
        after the first generates 0 tokens.

        init_request_resources() runs a single-block kernel and synchronizes. It cannot be
        scheduled while another persistent kernel occupies the SMs, so call it only while
        the GPU is idle. Time is recorded in timings['reset_ms'].
        """
        if self.mpk is None:
            raise RuntimeError("load() or compile() the kernel before set_prompts()")
        if not hasattr(self.mpk, "init_request_func"):
            raise RuntimeError("this MPK object has no init_request_func (use load(), not compile())")
        torch.cuda.current_stream().synchronize()     # prompt tensors written first
        t0 = time.perf_counter()
        self.mpk.init_request_func()
        self.timings.setdefault("reset_ms", []).append((time.perf_counter() - t0) * 1000.0)

    def expected_tokens(self):
        """Tokens each request should generate with ignore_eos (decode runs to max_seq)."""
        return [self.cfg.max_seq - int(p) for p in self.prompt_lengths.tolist()]

    def outputs(self):
        """Generated token ids per request (prompt excluded), as python lists."""
        res = []
        for r in range(self.cfg.batch):
            pl, st = int(self.prompt_lengths[r]), int(self.step[r])
            res.append(self.tokens[r, pl: st + 1].tolist())
        return res

    def text(self, r=0):
        return self.shared.tokenizer.decode(self.outputs()[r], skip_special_tokens=True)

    # -- run / yield / resume ----------------------------------------------------------------
    # MPK (patched) launches ASYNCHRONOUSLY: launch() returns while the GPU keeps decoding.
    def launch(self):
        # Sync only the current stream: torch.cuda.synchronize() would also wait for any
        # other persistent kernel still running.
        torch.cuda.current_stream().synchronize()
        self.mpk()

    def wait(self):
        """Block until the kernel has left the GPU (finished, or yielded)."""
        self.mpk.wait()

    def run(self):
        """Launch and wait for natural completion. Returns wall-clock ms."""
        t0 = time.perf_counter()
        self.launch()
        self.wait()
        return (time.perf_counter() - t0) * 1000.0

    def yield_now(self):
        """Request revocation and wait until the kernel has exited.
        Returns (yielded, ms); yielded is False if the kernel had already finished."""
        t0 = time.perf_counter()
        try:
            self.mpk.request_revocation()
            self.mpk.wait()
        except RuntimeError:          # finished before the yield took effect
            return False, (time.perf_counter() - t0) * 1000.0
        return bool(self.mpk.checkpoint_available), (time.perf_counter() - t0) * 1000.0

    def resume(self):
        """Relaunch from the saved checkpoint. Returns ms for the (async) resume call."""
        t0 = time.perf_counter()
        self.mpk.resume()
        return (time.perf_counter() - t0) * 1000.0

    def finalize(self):
        if self.mpk is not None:
            self.mpk.finalize()
            self.mpk = None
