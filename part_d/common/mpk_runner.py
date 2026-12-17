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
sys.path.insert(0, os.path.join(MIRAGE_HOME, "python"))
sys.path.insert(0, os.path.join(MIRAGE_HOME, "demo", "qwen3"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mirage as mi
from models.modeling_qwen3 import Qwen3ForCausalLM, plan_qwen3_kv_cache
from transformers import AutoTokenizer
from common.qwen3_graph import build_qwen3_graph

PADDED_VOCAB = 153600
PAGE_SIZE = 4096
GB = 1024 ** 3


def mem(tag=""):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    d = dict(tag=tag, allocated_gb=torch.cuda.memory_allocated() / GB,
             reserved_gb=torch.cuda.memory_reserved() / GB,
             device_used_gb=(total - free) / GB, device_total_gb=total / GB)
    print(f"[mem] {tag:45s} alloc={d['allocated_gb']:6.2f}  reserved={d['reserved_gb']:6.2f}  "
          f"device_used={d['device_used_gb']:6.2f} / {d['device_total_gb']:.1f} GB", flush=True)
    return d


def check_patched_mpk():
    ok = all(hasattr(mi.PersistentKernel, n) for n in ("request_revocation", "resume"))
    print(f"[mpk] mirage from {os.path.dirname(mi.__file__)}  yield API: {'yes' if ok else 'NO'}  "
          f"MPK_YIELD_MODE={os.environ.get('MPK_YIELD_MODE', '(default: task-boundary)')}")
    return ok


@dataclass
class KernelCfg:
    name: str
    batch: int
    batch_tokens: int
    max_seq: int
    num_workers: int = 0
    num_schedulers: int = 0
    ignore_eos: bool = True
    page_size: int = PAGE_SIZE
    min_pages: int = 16

    def pages(self):
        return max(self.min_pages, self.batch * -(-self.max_seq // self.page_size))


def kernel_dir(cache, cfg: KernelCfg, model_name):
    tag = (f"{cfg.name}__{model_name.split('/')[-1]}_b{cfg.batch}_t{cfg.batch_tokens}"
           f"_s{cfg.max_seq}_w{cfg.num_workers}_k{cfg.num_schedulers}")
    if cfg.page_size != PAGE_SIZE or cfg.min_pages != 16:
        tag += f"_p{cfg.page_size}_m{cfg.min_pages}"
    return os.path.join(cache, tag)


@dataclass
class Shared:
    model: object
    tokenizer: object
    lm_head_weight: torch.Tensor
    position_embeddings: tuple
    model_name: str
    timings: dict = field(default_factory=dict)


def load_shared(model_name="Qwen/Qwen3-1.7B", bg_cfg: KernelCfg = None) -> Shared:
    torch.set_default_dtype(torch.bfloat16)
    torch.cuda.set_device(0)
    t0 = time.time()
    with torch.device("cuda"):
        model = Qwen3ForCausalLM.from_pretrained(
            model_name, 1, max_num_pages=bg_cfg.pages(), page_size=bg_cfg.page_size).to("cuda")
    tok = AutoTokenizer.from_pretrained(model_name)
    h = model.config.hidden_size
    lm_head = torch.cat((model.lm_head.weight,
                         torch.zeros(PADDED_VOCAB - model.config.vocab_size, h, device="cuda")), 0)
    pos = model.model.rotary_emb(torch.arange(32768, device="cuda").unsqueeze(0))
    return Shared(model, tok, lm_head, pos, model_name, dict(load_model_s=time.time() - t0))


def allocate_kv_cache(shared: Shared, cfg: KernelCfg):
    m = shared.model.model
    c = shared.model.config
    plan = m.kv_plan
    if getattr(plan.groups[0], "block_size", cfg.page_size) != cfg.page_size:
        plan = plan_qwen3_kv_cache(c, 1, cfg.page_size)
    entry = (c.num_key_value_heads, c.head_dim)
    pool, views = plan.allocate_pool(
        {g.spec_name: [("k", entry, torch.bfloat16), ("v", entry, torch.bfloat16)]
         for g in plan.groups}, max_num_pages=cfg.pages())
    (gid,) = {g.group_id for g in plan.groups}
    return pool, (views[gid]["k"], views[gid]["v"])


class MPKKernel:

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

    def _create(self):
        a, sh = self.cfg, self.shared
        self.mpk = mi.PersistentKernel(
            mode="offline", world_size=1, mpi_rank=0,
            num_workers=self.num_workers, num_local_schedulers=self.num_schedulers,
            num_remote_schedulers=0, max_seq_length=a.max_seq,
            max_num_batched_requests=a.batch, max_num_batched_tokens=a.batch_tokens,
            max_num_pages=a.pages(), page_size=a.page_size,
            eos_token_id=-1 if a.ignore_eos else sh.model.config.eos_token_id,
            meta_tensors=self.meta, profiler_tensor=None, trace_name="",
            spec_decode_config=None, use_cutlass_kernel=True)
        build_qwen3_graph(self.mpk, sh.model, self.kv, sh.lm_head_weight,
                          sh.position_embeddings, self.input_tokens, self.output_tokens)

    def compile(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        self._create()
        self.mpk.compile(output_dir=out_dir)
        self.timings["compile_s"] = time.time() - t0
        return self

    def load(self, out_dir):
        t0 = time.time()
        self._create()
        self.mpk.load_mpk_kernel(output_dir=out_dir)
        self.timings["load_s"] = time.time() - t0
        return self

    def set_prompts(self, prompts, chat=False):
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


        if self.mpk is None:
            raise RuntimeError("load() or compile() the kernel before set_prompts()")
        if not hasattr(self.mpk, "init_request_func"):
            raise RuntimeError("this MPK object has no init_request_func (use load(), not compile())")
        torch.cuda.current_stream().synchronize()
        t0 = time.perf_counter()
        self.mpk.init_request_func()
        self.timings.setdefault("reset_ms", []).append((time.perf_counter() - t0) * 1000.0)

    def expected_tokens(self):
        return [self.cfg.max_seq - int(p) for p in self.prompt_lengths.tolist()]

    def outputs(self):
        res = []
        for r in range(self.cfg.batch):
            pl, st = int(self.prompt_lengths[r]), int(self.step[r])
            res.append(self.tokens[r, pl: st + 1].tolist())
        return res

    def text(self, r=0):
        return self.shared.tokenizer.decode(self.outputs()[r], skip_special_tokens=True)

    def launch(self):
        torch.cuda.current_stream().synchronize()
        self.mpk()

    def wait(self):
        self.mpk.wait()

    def run(self):
        t0 = time.perf_counter()
        self.launch()
        self.wait()
        return (time.perf_counter() - t0) * 1000.0

    def yield_now(self):
        t0 = time.perf_counter()
        try:
            self.mpk.request_revocation()
            self.mpk.wait()
        except RuntimeError:
            return False, (time.perf_counter() - t0) * 1000.0
        return bool(self.mpk.checkpoint_available), (time.perf_counter() - t0) * 1000.0

    def resume(self):
        t0 = time.perf_counter()
        self.mpk.resume()
        return (time.perf_counter() - t0) * 1000.0

    def finalize(self):
        if self.mpk is not None:
            self.mpk.finalize()
            self.mpk = None
