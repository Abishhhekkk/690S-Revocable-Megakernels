"""Qwen3 MPK task graph.

Same layers and grid sizes as MPK's tests/ci-tests/run_batch_perf.py (upstream ed771bda,
Apache-2.0), with two changes:
  * kv_cache is a parameter, so each kernel can use its own KV cache;
  * all weights come from the passed-in model, so kernels built from the same model share
    the weight tensors.
"""
import torch


def grid_for_rmsnorm_linear_layer(size: int, use_cutlass_kernel: bool = True):
    # same as demo/qwen3/demo.py
    if size % 64 == 0 and not use_cutlass_kernel:
        return size // 64
    if size / 96 > 400:
        assert size % 256 == 0, f"FATAL: Linear layer size not support, it's {size}."
        return size // 256
    if size % 96 == 0:
        return 96
    elif size % 64 == 0:
        return 64


def build_qwen3_graph(mpk, model, kv_cache, lm_head_weight, position_embeddings,
                      input_tokens, output_tokens):
    """Add the whole Qwen3 forward pass to `mpk` (a mi.PersistentKernel).

    kv_cache: (k_cache, v_cache) tensors shaped like model.model.kv_cache.
    """
    import mirage as mi

    T = mpk.max_num_batched_tokens
    cfg = model.config
    hidden_size = cfg.hidden_size
    intermediate_size = cfg.intermediate_size
    vocab_size = 153600                     # padded, see lm_head_weight
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    fused_outdim_1 = (num_q_heads + 2 * num_kv_heads) * head_dim
    fused_outdim_2 = 2 * intermediate_size
    assert lm_head_weight.shape[0] == vocab_size

    def buf(name, dims, dtype=mi.bfloat16):
        return mpk.new_tensor(dims=dims, dtype=dtype, name=name, io_category="cuda_tensor")

    x = mpk.attach_input(torch_tensor=input_tokens, name="input_token")
    cos_pos_embed = mpk.attach_input(torch_tensor=position_embeddings[0][0, :4096, :],
                                     name="cos_position_embedding")
    sin_pos_embed = mpk.attach_input(torch_tensor=position_embeddings[1][0, :4096, :],
                                     name="sin_position_embedding")

    y = buf("embed_out", (T, hidden_size))
    rmsnorm_out = buf("rmsnorm_out", (T, hidden_size))
    attn_in = buf("attn_in", (T, fused_outdim_1))
    attn_out = buf("attn_out", (T, num_q_heads * head_dim))
    attn_proj_out = buf("attn_proj_out", (T, hidden_size))
    mlp_mid = buf("mlp_mid", (T, fused_outdim_2))
    silu_mul_out = buf("silu_mul_out", (T, intermediate_size))
    mlp_out = buf("mlp_out", (T, hidden_size))
    argmax_in = buf("argmax_in", (T, vocab_size))
    argmax_part_value = buf("argmax_part_value", (T, mpk.num_workers))
    argmax_part_index = buf("argmax_part_index", (T, mpk.num_workers), mi.int64)
    argmax_out = mpk.attach_input(torch_tensor=output_tokens, name="output_token")

    # embedding
    w = mpk.attach_input(torch_tensor=model.model.embed_tokens.weight, name="embed_tokens")
    mpk.embed_layer(input=x, weight=w, output=y, grid_dim=(1, 1, 1), block_dim=(128, 1, 1),
                    input_source=1)
    x = y

    props = torch.cuda.get_device_properties(0)
    use_splitk = (props.major * 10 + props.minor) == 100   # B200 only, as upstream

    for i, layer in enumerate(model.model.layers):
        w_norm = mpk.attach_input(torch_tensor=layer.input_layernorm.weight,
                                  name=f"layer_{i}_input_layernorm")
        w_q = mpk.attach_input(torch_tensor=layer.self_attn.q_proj.weight, name=f"layer_{i}_q_proj")
        w_k = mpk.attach_input(torch_tensor=layer.self_attn.k_proj.weight, name=f"layer_{i}_k_proj")
        w_v = mpk.attach_input(torch_tensor=layer.self_attn.v_proj.weight, name=f"layer_{i}_v_proj")
        w_qkv = mpk.shuffle_tensors(inputs=[w_q, w_k, w_v], shuffled_dim=0,
                                    num_groups=num_kv_heads, name=f"layer_{i}_qkv_proj")
        mpk.rmsnorm_layer(input=x, weight=w_norm, output=rmsnorm_out,
                          grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
        mpk.linear_layer(input=rmsnorm_out, weight=w_qkv, output=attn_in,
                         grid_dim=(grid_for_rmsnorm_linear_layer(w_qkv.dim(0)), 1, 1),
                         block_dim=(128, 1, 1))

        w_q_norm = mpk.attach_input(torch_tensor=layer.self_attn.q_norm.weight, name=f"layer_{i}_q_norm")
        w_k_norm = mpk.attach_input(torch_tensor=layer.self_attn.k_norm.weight, name=f"layer_{i}_k_norm")
        # per-kernel KV cache
        k_cache = mpk.attach_input(torch_tensor=kv_cache[0][i], name=f"layer_{i}_k_cache")
        v_cache = mpk.attach_input(torch_tensor=kv_cache[1][i], name=f"layer_{i}_v_cache")
        mpk.paged_attention_layer(input=attn_in, k_cache=k_cache, v_cache=v_cache,
                                  q_norm=w_q_norm, k_norm=w_k_norm,
                                  cos_pos_embed=cos_pos_embed, sin_pos_embed=sin_pos_embed,
                                  output=attn_out,
                                  grid_dim=(mpk.max_num_batched_requests, num_kv_heads, 1),
                                  block_dim=(128, 1, 1))

        w = mpk.attach_input(torch_tensor=layer.self_attn.o_proj.weight, name=f"layer_{i}_o_proj")
        if use_splitk:
            attn_proj_out = x
            mpk.splitk_linear_layer(input=attn_out, weight=w, output=attn_proj_out,
                                    grid_dim=(hidden_size // 128, 128 * 128 // hidden_size, 1),
                                    block_dim=(256, 1, 1))
        else:
            mpk.linear_with_residual_layer(input=attn_out, weight=w, residual=x, output=attn_proj_out,
                                           grid_dim=(hidden_size // 64, 1, 1), block_dim=(128, 1, 1))
        x = attn_proj_out

        w_norm = mpk.attach_input(torch_tensor=layer.post_attention_layernorm.weight,
                                  name=f"layer_{i}_post_attn_layernorm")
        w_gate = mpk.attach_input(torch_tensor=layer.mlp.gate_proj.weight, name=f"layer_{i}_gate_proj")
        w_up = mpk.attach_input(torch_tensor=layer.mlp.up_proj.weight, name=f"layer_{i}_up_proj")
        rmsnorm_num_tasks = grid_for_rmsnorm_linear_layer(w_gate.dim(0) + w_up.dim(0))
        w_gatedup = mpk.shuffle_tensors(inputs=[w_gate, w_up], shuffled_dim=0,
                                        num_groups=rmsnorm_num_tasks // 2,
                                        name=f"layer_{i}_gatedup_proj")
        mpk.rmsnorm_layer(input=x, weight=w_norm, output=rmsnorm_out,
                          grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
        mpk.linear_layer(input=rmsnorm_out, weight=w_gatedup, output=mlp_mid,
                         grid_dim=(rmsnorm_num_tasks, 1, 1), block_dim=(128, 1, 1))
        mpk.silu_mul_layer(input=mlp_mid, output=silu_mul_out,
                           grid_dim=(rmsnorm_num_tasks // 2, 1, 1), block_dim=(128, 1, 1))
        w = mpk.attach_input(torch_tensor=layer.mlp.down_proj.weight, name=f"layer_{i}_down_proj")
        if use_splitk:
            mlp_out = x
            mpk.splitk_linear_layer(input=silu_mul_out, weight=w, output=mlp_out,
                                    grid_dim=(hidden_size // 128, 128 * 128 // hidden_size, 1),
                                    block_dim=(256, 1, 1))
        else:
            mpk.linear_with_residual_layer(input=silu_mul_out, weight=w, residual=x, output=mlp_out,
                                           grid_dim=(hidden_size // 64, 1, 1), block_dim=(128, 1, 1))
        x = mlp_out

    # final norm + lm_head + two-stage argmax (spread over all workers)
    w_norm = mpk.attach_input(torch_tensor=model.model.norm.weight, name="model_norm_weight")
    w_proj = mpk.attach_input(torch_tensor=lm_head_weight, name="lm_head")
    mpk.rmsnorm_layer(input=x, weight=w_norm, output=rmsnorm_out,
                      grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
    mpk.linear_layer(input=rmsnorm_out, weight=w_proj, output=argmax_in,
                     grid_dim=(mpk.num_workers, 1, 1), block_dim=(128, 1, 1))
    mpk.argmax_partial_layer(input=argmax_in, output=(argmax_part_value, argmax_part_index),
                             grid_dim=(mpk.num_workers, 1, 1), block_dim=(128, 1, 1))
    mpk.argmax_reduce_layer(input=(argmax_part_value, argmax_part_index), output=argmax_out,
                            grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
    return mpk
