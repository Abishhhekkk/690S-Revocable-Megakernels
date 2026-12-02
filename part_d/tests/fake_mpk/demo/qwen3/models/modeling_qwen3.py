"""Fake Qwen3 model for CPU tests: same attribute names, tiny tensors."""
import torch


class _Cfg:
    hidden_size, intermediate_size, num_hidden_layers = 8, 6144, 2
    num_attention_heads, num_key_value_heads, head_dim = 16, 8, 128
    vocab_size, eos_token_id = 151936, 151645


class _W:
    def __init__(self, *shape, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.weight = torch.randn(*shape, generator=g, device="cpu")


class _Group:
    spec_name, group_id = "attention", 0


class _Plan:
    groups = [_Group()]

    def allocate_pool(self, spec, max_num_pages):
        # real view shape is (layers, pages, page_size, heads, dim); tiny here
        pool = torch.zeros(2, _Cfg.num_hidden_layers, max_num_pages, 64, device="cpu")
        return pool, {0: {"k": pool[0], "v": pool[1]}}


class _Layer:
    def __init__(self, i):
        class A: pass
        class M: pass
        self.input_layernorm, self.post_attention_layernorm = _W(8, seed=i), _W(8, seed=i + 1)
        self.self_attn = A()
        for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            setattr(self.self_attn, n, _W(8, 8, seed=i + 2))
        self.mlp = M()
        for n, rows in (("gate_proj", 6144), ("up_proj", 6144), ("down_proj", 8)):
            setattr(self.mlp, n, _W(rows, 1, seed=i + 3))


class _Inner:
    def __init__(self, max_num_pages):
        self.kv_plan = _Plan()
        _, v = self.kv_plan.allocate_pool(None, max_num_pages)
        self.kv_cache = (v[0]["k"], v[0]["v"])
        self.embed_tokens = _W(16, 8, seed=7)
        self.layers = [_Layer(i) for i in range(_Cfg.num_hidden_layers)]
        self.norm = _W(8, seed=9)

    def rotary_emb(self, positions):
        n = positions.shape[-1]
        return torch.zeros(1, n, 4), torch.zeros(1, n, 4)


class Qwen3ForCausalLM:
    def __init__(self, max_num_pages):
        self.config = _Cfg()
        self.model = _Inner(max_num_pages)
        self.lm_head = _W(_Cfg.vocab_size, 8, seed=11)

    @classmethod
    def from_pretrained(cls, name, world_size, max_num_pages, page_size):
        return cls(max_num_pages)

    def to(self, *a):
        return self

    def parameters(self):
        yield self.lm_head.weight
        yield self.model.embed_tokens.weight


def plan_qwen3_kv_cache(*a, **k):
    return _Plan()
