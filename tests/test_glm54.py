"""Unit tests for GLM-5.4 (`siphon/models/glm54.py`)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from siphon.engine import format_chat_prompt
from siphon.models.glm54 import (
    GlmLoopConfig,
    GlmLoopLayer,
    GlmLoopModel,
    Int4G64Batched3D,
    Int4G64Lin,
    _orthonormal_hadamard_np,
    _rope_inv_freq_np,
)
from siphon.parity import LayerCaptureContext
from siphon.quant import quantize_int4_g64_np, qwen4_expert_layout
from siphon.tpu_sync_pool import TpuSyncExpertPool


def _butterfly_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Reference butterfly Hadamard from HuggingFace `modular_glm_loop.py`."""
    width = x.shape[-1]
    values = x.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return values * (width ** -0.5)


def _make_i4_lin(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.05) -> Int4G64Lin:
    w = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
    p_u8, s_u16 = quantize_int4_g64_np(w)
    p_i32 = np.ascontiguousarray(p_u8).view(np.int32).reshape(rows, cols // 8)
    s_i16 = np.ascontiguousarray(s_u16).view(np.int16).reshape(rows, cols // 64)
    return Int4G64Lin(torch.from_numpy(p_i32), torch.from_numpy(s_i16).view(torch.bfloat16), rows, cols)


def _make_i4_3d(
    rng: np.random.Generator, h: int, out_h: int, in_h: int, scale: float = 0.05
) -> Int4G64Batched3D:
    w = rng.normal(0.0, scale, size=(h * out_h, in_h)).astype(np.float32)
    p_u8, s_u16 = quantize_int4_g64_np(w)
    p_i32 = np.ascontiguousarray(p_u8).view(np.int32).reshape(h * out_h, in_h // 8)
    s_i16 = np.ascontiguousarray(s_u16).view(np.int16).reshape(h * out_h, in_h // 64)
    return Int4G64Batched3D(
        torch.from_numpy(p_i32), torch.from_numpy(s_i16).view(torch.bfloat16), h, out_h, in_h
    )


def _build_tiny_glm54(*, index_topk: int = 32, loop_swa_window: int = 4) -> GlmLoopModel:
    """Build a tiny synthetic GLM-5.4 (5 physical -> 7 effective layers: L0 dense, L1..4 MoE, loop L1..3)."""
    rng = np.random.default_rng(42)
    cfg = GlmLoopConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=5,
        first_k_dense_replace=1,
        num_attention_heads=2,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        index_n_heads=2,
        index_head_dim=64,
        index_topk=index_topk,
        indexer_norm_eps=1e-6,
        indexer_full=(True, False, True, False, False),
        loop_start=1,
        loop_end=3,
        loop_cycles=2,
        loop_swa_window=loop_swa_window,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        moe_intermediate_size=64,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        eos_token_id=0,
    )
    dev = torch.device("cpu")
    emb_cpu = torch.from_numpy(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)).astype(np.float32))
    final_norm = torch.ones(cfg.hidden_size, dtype=torch.float32)
    lm_head = _make_i4_lin(rng, cfg.vocab_size, cfg.hidden_size)
    loop_gate_w = [
        torch.from_numpy(rng.normal(0.0, 0.05, size=(1, cfg.hidden_size)).astype(np.float32))
        for _ in range(cfg.loop_cycles)
    ]
    loop_gate_b = [torch.tensor([0.2 * (ci + 1)], dtype=torch.float32) for ci in range(cfg.loop_cycles)]
    rope_inv_freq = torch.from_numpy(_rope_inv_freq_np(cfg.qk_rope_head_dim, cfg.rope_theta))
    hadamard_mat = torch.from_numpy(_orthonormal_hadamard_np(cfg.index_head_dim))

    layout = qwen4_expert_layout(cfg.hidden_size, cfg.moe_intermediate_size)
    slot_rows, slot_cols = layout["slot_shape"]
    n_moe = cfg.num_hidden_layers - cfg.first_k_dense_replace
    expert_slots = {}
    for gid in range(n_moe * cfg.n_routed_experts):
        gp, gs = quantize_int4_g64_np(
            rng.normal(0.0, 0.05, size=(cfg.moe_intermediate_size, cfg.hidden_size)).astype(np.float32)
        )
        up, us = quantize_int4_g64_np(
            rng.normal(0.0, 0.05, size=(cfg.moe_intermediate_size, cfg.hidden_size)).astype(np.float32)
        )
        dp, ds = quantize_int4_g64_np(
            rng.normal(0.0, 0.05, size=(cfg.hidden_size, cfg.moe_intermediate_size)).astype(np.float32)
        )
        buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
        buf[layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = np.concatenate([gp, up], axis=0).reshape(-1)
        buf[layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = (
            np.concatenate([gs, us], axis=0).view(np.uint8).reshape(-1)
        )
        buf[layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dp.reshape(-1)
        buf[layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = ds.view(np.uint8).reshape(-1)
        expert_slots[gid] = buf.view(np.int32).reshape(slot_rows, slot_cols)

    pool = TpuSyncExpertPool(
        num_layers=n_moe,
        num_experts_per_layer=cfg.n_routed_experts,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=n_moe * cfg.n_routed_experts,
        use_tpu_sync=False,
        on_demand_loader=lambda gid: expert_slots[gid],
        device=dev,
    )
    pool.finalize_loading(warm_priority_ids=list(range(n_moe * cfg.n_routed_experts)))

    layers = []
    idx_slot = 0
    for il in range(cfg.num_hidden_layers):
        is_dense = il < cfg.first_k_dense_replace
        is_ix_full = cfg.indexer_full[il]
        slot = idx_slot if is_ix_full else -1
        if is_ix_full:
            idx_slot += 1

        mods = nn.ModuleDict()
        bufs = {
            "attn_norm": torch.ones(cfg.hidden_size, dtype=torch.float32),
            "q_a_norm": torch.ones(cfg.q_lora_rank, dtype=torch.float32),
            "kv_a_norm": torch.ones(cfg.kv_lora_rank, dtype=torch.float32),
            "ffn_norm": torch.ones(cfg.hidden_size, dtype=torch.float32),
        }
        mods["wq_a"] = _make_i4_lin(rng, cfg.q_lora_rank, cfg.hidden_size)
        mods["wq_b"] = _make_i4_lin(rng, cfg.num_attention_heads * cfg.qk_head_dim, cfg.q_lora_rank)
        mods["wkv_a"] = _make_i4_lin(rng, cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.hidden_size)
        mods["wk_b"] = _make_i4_3d(rng, cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_nope_head_dim)
        mods["wv_b"] = _make_i4_3d(rng, cfg.num_attention_heads, cfg.v_head_dim, cfg.kv_lora_rank)
        mods["wo"] = _make_i4_lin(rng, cfg.hidden_size, cfg.num_attention_heads * cfg.v_head_dim)

        if is_ix_full:
            mods["idx_q_b"] = _make_i4_lin(rng, cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)
            mods["idx_k"] = _make_i4_lin(rng, cfg.index_head_dim, cfg.hidden_size)
            bufs["idx_k_norm_w"] = torch.ones(cfg.index_head_dim, dtype=torch.float32)
            bufs["idx_k_norm_b"] = torch.zeros(cfg.index_head_dim, dtype=torch.float32)
            bufs["idx_proj_w"] = torch.from_numpy(
                rng.normal(0.0, 0.1, size=(cfg.index_n_heads, cfg.hidden_size)).astype(np.float32)
            )

        if is_dense:
            mods["f_gate"] = _make_i4_lin(rng, cfg.intermediate_size, cfg.hidden_size)
            mods["f_up"] = _make_i4_lin(rng, cfg.intermediate_size, cfg.hidden_size)
            mods["f_down"] = _make_i4_lin(rng, cfg.hidden_size, cfg.intermediate_size)
        else:
            bufs["gate_w"] = torch.from_numpy(
                rng.normal(0.0, 0.1, size=(cfg.n_routed_experts, cfg.hidden_size)).astype(np.float32)
            )
            bufs["gate_bias"] = torch.from_numpy(
                rng.normal(0.0, 0.05, size=(cfg.n_routed_experts,)).astype(np.float32)
            )
            mods["s_gate"] = _make_i4_lin(rng, cfg.moe_intermediate_size, cfg.hidden_size)
            mods["s_up"] = _make_i4_lin(rng, cfg.moe_intermediate_size, cfg.hidden_size)
            mods["s_down"] = _make_i4_lin(rng, cfg.hidden_size, cfg.moe_intermediate_size)

        layers.append(GlmLoopLayer(il, is_dense, is_ix_full, slot, mods, bufs))

    return GlmLoopModel(
        cfg=cfg,
        reader=None,
        final_norm=final_norm,
        lm_head=lm_head,
        layers=layers,
        rope_inv_freq=rope_inv_freq,
        hadamard_mat=hadamard_mat,
        loop_gate_w=loop_gate_w,
        loop_gate_b=loop_gate_b,
        expert_pool=pool,
        expert_layout=layout,
        device=dev,
        embed_weight_cpu=emb_cpu,
    )


def test_hadamard_matches_butterfly_reference():
    torch.manual_seed(0)
    x = torch.randn(5, 4, 128, dtype=torch.float32)
    h = torch.from_numpy(_orthonormal_hadamard_np(128))
    y_mat = torch.matmul(x, h)
    y_ref = _butterfly_hadamard(x)
    assert torch.allclose(y_mat, y_ref, atol=1e-5, rtol=1e-5)
    # Orthonormality check: H^T H = I
    eye = torch.matmul(h.T, h)
    assert torch.allclose(eye, torch.eye(128), atol=1e-5)


def test_glm54_config_effective_layers_and_chat_template():
    cfg = GlmLoopConfig()
    assert cfg.num_hidden_layers == 78
    assert cfg.effective_num_hidden_layers == 106
    assert cfg.loop_width == 28
    assert cfg.has_loop

    prompt = format_chat_prompt("glm_loop", [{"role": "user", "content": "Hello"}], reasoning_effort=0.0)
    assert prompt == "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Hello<|assistant|><think></think>"

    prompt_think = format_chat_prompt("glm_loop", [{"role": "user", "content": "Hello"}], reasoning_effort=1.0)
    assert prompt_think == "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hello<|assistant|><think>"


def test_glm54_prefill_matches_incremental_decode_and_capture():
    model = _build_tiny_glm54(index_topk=32, loop_swa_window=3)
    tokens = [1, 5, 12, 7, 3, 19, 2]

    # Full prefill with activation capture
    cache_full = model.create_cache(max_ctx=16)
    with LayerCaptureContext(model.device) as cap:
        logits_full = model(tokens, cache_full, return_last_only=False)
        captured = cap.materialize()

    # Expected capture keys: embed + 7 effective visits + 2 cycle damp gates
    expected_keys = [
        "embed",
        "visit.000.layer.00",
        "visit.001.layer.01",
        "visit.002.layer.02",
        "loop.cycle0_gate",
        "visit.003.layer.01",
        "visit.004.layer.02",
        "loop.cycle1_gate",
        "visit.005.layer.03",
        "visit.006.layer.04",
    ]
    assert list(captured.keys()) == expected_keys

    # Incremental token-by-token decode must match full prefill across SWA-3 + loop cycle 1
    cache_inc = model.create_cache(max_ctx=16)
    inc_logits = []
    for tok in tokens:
        inc_logits.append(model([tok], cache_inc, return_last_only=True))
    logits_inc = torch.cat(inc_logits, dim=0)

    max_diff = (logits_full - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"Prefill vs incremental decode mismatch: max_diff={max_diff}"


def test_glm54_sparse_dsa_indexer_active_matches_incremental_decode():
    # Force active top-k sparse indexing (max_ctx=12 > index_topk=3)
    model = _build_tiny_glm54(index_topk=3, loop_swa_window=3)
    tokens = [2, 8, 15, 4, 21, 9, 11, 6]

    cache_full = model.create_cache(max_ctx=12)
    logits_full = model(tokens, cache_full, return_last_only=False)

    cache_inc = model.create_cache(max_ctx=12)
    inc_logits = [model([tok], cache_inc, return_last_only=True) for tok in tokens]
    logits_inc = torch.cat(inc_logits, dim=0)

    max_diff = (logits_full - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"DSA sparse top-k prefill vs decode mismatch: max_diff={max_diff}"
