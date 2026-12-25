"""Unit & numerical equivalence tests for `siphon/kernels.py` (WY-GDN, compiled INT4-g64, ragged_dot MoE, dense slabs)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from siphon.kernels import (
    _gdn_chunk_wy_impl,
    eval_int4_g64_dense_slabs_fast,
    eval_int4_g64_experts_decode_fast,
    eval_int4_g64_moe_ragged,
    gdn_recurrence_fast,
    int4_g64_linear_fast,
    int8_linear_fast,
)
from siphon.quant import (
    dequant_int4_g64_torch,
    fetch_single_blob,
    pair_int4_g64_layout,
    quantize_int4_g64_np,
    quantize_int8_rowwise_np,
    qwen4_expert_layout,
    slice_blob_u8,
)
from siphon.tpu_sync_pool import HAS_TORCH_TPU, get_device, sync_device


def _gdn_sequential_ref(q, k, v, log_g, beta, st, inv_sqrt_s):
    g = torch.exp(log_g)
    outs = []
    cur = st.clone()
    for t in range(q.shape[0]):
        qt, kt, vt, gt, bt = q[t], k[t], v[t], g[t], beta[t]
        sk = (cur * kt.unsqueeze(1)).sum(dim=-1)
        delta = (vt - gt.unsqueeze(-1) * sk) * bt.unsqueeze(-1)
        cur = gt[:, None, None] * cur + delta.unsqueeze(-1) * kt.unsqueeze(1)
        ot = (cur * qt.unsqueeze(1)).sum(dim=-1) * inv_sqrt_s
        outs.append(ot)
    return torch.stack(outs, dim=0), cur


@pytest.mark.parametrize("T", [1, 7, 32, 64, 80])
def test_wy_gdn_matches_sequential_recurrence(T: int):
    torch.manual_seed(123 + T)
    H, S = 4, 32
    dev = get_device(prefer_tpu=True)
    q = F.normalize(torch.randn(T, H, S, dtype=torch.float32), dim=-1).to(dev)
    k = F.normalize(torch.randn(T, H, S, dtype=torch.float32), dim=-1).to(dev)
    v = torch.randn(T, H, S, dtype=torch.float32).to(dev) * 0.5
    log_g = (-torch.rand(T, H, dtype=torch.float32) * 0.8 - 0.05).to(dev)
    beta = torch.sigmoid(torch.randn(T, H, dtype=torch.float32)).to(dev)
    st0 = torch.randn(H, S, S, dtype=torch.float32).to(dev) * 0.1
    inv_sqrt_s = 1.0 / math.sqrt(S)

    out_ref, st_ref = _gdn_sequential_ref(q.cpu(), k.cpu(), v.cpu(), log_g.cpu(), beta.cpu(), st0.cpu(), inv_sqrt_s)
    out_fast, st_fast = gdn_recurrence_fast(q, k, v, log_g, beta, st0, inv_sqrt_s)
    sync_device(dev)

    out_diff = (out_fast.cpu() - out_ref).abs().max().item()
    st_diff = (st_fast.cpu() - st_ref).abs().max().item()
    assert out_diff < 5e-3, f"WY-GDN output mismatch for T={T}: {out_diff}"
    assert st_diff < 5e-3, f"WY-GDN state mismatch for T={T}: {st_diff}"


def test_compiled_int4_and_int8_linear_match_reference():
    rng = np.random.default_rng(7)
    dev = get_device(prefer_tpu=True)
    T, D, O = 16, 256, 512
    x_np = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    w_np = rng.normal(0.0, 0.1, size=(O, D)).astype(np.float32)

    # INT8
    wq_np, ws_np = quantize_int8_rowwise_np(w_np)
    ref8 = x_np @ (wq_np.astype(np.float32) * ws_np[:, None]).T
    y8 = int8_linear_fast(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(wq_np).to(dev),
        torch.from_numpy(ws_np).to(dev),
    )
    sync_device(dev)
    assert np.max(np.abs(y8.cpu().numpy() - ref8)) < 0.05

    # INT4-g64
    p_u8, s_u16 = quantize_int4_g64_np(w_np)
    p_i32 = torch.from_numpy(np.ascontiguousarray(p_u8).view(np.int32).reshape(O, D // 8)).to(dev)
    s_bf16 = torch.from_numpy(np.ascontiguousarray(s_u16).view(np.int16).reshape(O, D // 64)).view(torch.bfloat16).to(dev)
    y4 = int4_g64_linear_fast(torch.from_numpy(x_np).to(dev), p_i32, s_bf16, O, D)
    sync_device(dev)
    # Compare against unpacked INT4 reference
    w_unp = dequant_int4_g64_torch(
        torch.from_numpy(p_u8.reshape(-1)), torch.from_numpy(s_u16.view(np.uint8).reshape(-1)), O, D
    ).to(torch.float32).numpy()
    ref4 = x_np @ w_unp.T
    assert np.max(np.abs(y4.cpu().numpy() - ref4)) < 0.05


def _pack_synthetic_pool(rng, n_slots: int, D: int, I: int, dev: torch.device):
    layout = qwen4_expert_layout(D, I)
    rows, cols = layout["slot_shape"]
    pool_np = np.zeros((n_slots, rows, cols), dtype=np.int32)
    for s in range(n_slots):
        gp, gs = quantize_int4_g64_np(rng.normal(0.0, 0.08, size=(I, D)).astype(np.float32))
        up, us = quantize_int4_g64_np(rng.normal(0.0, 0.08, size=(I, D)).astype(np.float32))
        dp, ds = quantize_int4_g64_np(rng.normal(0.0, 0.08, size=(D, I)).astype(np.float32))
        buf = np.zeros(rows * cols * 4, dtype=np.uint8)
        buf[layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = np.concatenate([gp, up], axis=0).reshape(-1)
        buf[layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = (
            np.concatenate([gs, us], axis=0).view(np.uint8).reshape(-1)
        )
        buf[layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dp.reshape(-1)
        buf[layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = ds.view(np.uint8).reshape(-1)
        pool_np[s] = buf.view(np.int32).reshape(rows, cols)
    return torch.from_numpy(pool_np).to(dev), layout


def test_batched_dense_slabs_matches_per_slab_loop():
    rng = np.random.default_rng(11)
    dev = get_device(prefer_tpu=True)
    D, slice_i, n_slabs = 256, 128, 6
    pool, lay = _pack_synthetic_pool(rng, n_slabs, D, slice_i, dev)
    x = torch.from_numpy(rng.normal(0.0, 0.3, size=(5, D)).astype(np.float32)).to(dev)

    for act_name in ("silu", "gelu_tanh"):
        fast_out = eval_int4_g64_dense_slabs_fast(pool, list(range(n_slabs)), x, lay, activation=act_name, batch_size=6)
        sync_device(dev)

        # Reference on CPU
        pool_c = pool.cpu()
        x_c = x.cpu()
        ref = torch.zeros_like(x_c)
        for sid in range(n_slabs):
            blob = fetch_single_blob(pool_c, sid)
            w_gu = dequant_int4_g64_torch(
                slice_blob_u8(blob, lay["gu_p_off"], lay["gu_p_bytes"]),
                slice_blob_u8(blob, lay["gu_s_off"], lay["gu_s_bytes"]),
                2 * slice_i,
                D,
            ).to(torch.float32)
            w_dn = dequant_int4_g64_torch(
                slice_blob_u8(blob, lay["dn_p_off"], lay["dn_p_bytes"]),
                slice_blob_u8(blob, lay["dn_s_off"], lay["dn_s_bytes"]),
                D,
                slice_i,
            ).to(torch.float32)
            gu = x_c @ w_gu.T
            a = F.gelu(gu[:, :slice_i], approximate="tanh") * gu[:, slice_i:] if act_name == "gelu_tanh" else F.silu(gu[:, :slice_i]) * gu[:, slice_i:]
            ref = ref + a @ w_dn.T
        assert (fast_out.cpu() - ref).abs().max().item() < 0.05


def test_ragged_dot_moe_prefill_and_decode_match_reference():
    rng = np.random.default_rng(19)
    dev = get_device(prefer_tpu=True)
    D, I, E, T, K = 256, 128, 12, 10, 4
    pool, lay = _pack_synthetic_pool(rng, E, D, I, dev)
    x_c = torch.from_numpy(rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32))
    slot_mat = [rng.choice(E, size=K, replace=False).tolist() for _ in range(T)]
    w_c = torch.softmax(torch.from_numpy(rng.normal(0.0, 1.0, size=(T, K)).astype(np.float32)), dim=-1)

    # CPU ground truth
    pool_c = pool.cpu()
    ref = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            sid = slot_mat[t][k]
            blob = fetch_single_blob(pool_c, sid)
            w_gu = dequant_int4_g64_torch(
                slice_blob_u8(blob, lay["gu_p_off"], lay["gu_p_bytes"]),
                slice_blob_u8(blob, lay["gu_s_off"], lay["gu_s_bytes"]),
                2 * I,
                D,
            ).to(torch.float32)
            w_dn = dequant_int4_g64_torch(
                slice_blob_u8(blob, lay["dn_p_off"], lay["dn_p_bytes"]),
                slice_blob_u8(blob, lay["dn_s_off"], lay["dn_s_bytes"]),
                D,
                I,
            ).to(torch.float32)
            gu = x_c[t : t + 1] @ w_gu.T
            a = F.silu(gu[:, :I]) * gu[:, I:]
            ref[t] += w_c[t, k] * (a @ w_dn.T).squeeze(0)

    # Test decode kernel (T=1)
    dec0 = eval_int4_g64_experts_decode_fast(pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), lay)
    sync_device(dev)
    assert (dec0.cpu() - ref[0]).abs().max().item() < 0.05

    # Test ragged_dot prefill kernel on TPU
    if HAS_TORCH_TPU:
        r_out = eval_int4_g64_moe_ragged(pool, x_c.to(dev), slot_mat, w_c.to(dev), lay)
        assert r_out is not None
        sync_device(dev)
        assert (r_out.cpu() - ref).abs().max().item() < 0.05


@pytest.mark.parametrize("is_swa", [False, True])
def test_sdpa_gqa_cached_fast_matches_reference(is_swa: bool):
    from siphon.kernels import sdpa_gqa_cached_fast

    torch.manual_seed(41 + int(is_swa))
    dev = get_device(prefer_tpu=True)
    T, n_head, n_kv, hd, cap = 8, 8, 2, 64, 32
    pos_start = 10
    positions = pos_start + torch.arange(T, dtype=torch.long)
    slot_ids = torch.arange(cap, dtype=torch.long)
    q = torch.randn(T, n_head, hd, dtype=torch.float32) * 0.3
    k_cache = torch.randn(cap, n_kv, hd, dtype=torch.float32) * 0.3
    v_cache = torch.randn(cap, n_kv, hd, dtype=torch.float32) * 0.3
    scale = 1.0 / math.sqrt(hd)

    if is_swa:
        dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
        key_pos = positions.unsqueeze(1) - dist
        mask = (key_pos >= 0) & (dist < cap)
    else:
        mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
    q_g = q.reshape(T, n_kv, n_head // n_kv, hd)
    scores = torch.einsum("tgrd,sgd->tgrs", q_g, k_cache).reshape(T, n_head, cap) * scale
    scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("tgrs,sgd->tgrd", probs.reshape(T, n_kv, n_head // n_kv, cap), v_cache).reshape(T, n_head * hd)

    out = sdpa_gqa_cached_fast(
        q.to(dev), k_cache.to(dev), v_cache.to(dev), positions.to(dev), slot_ids.to(dev), is_swa=is_swa, scale=scale
    )
    sync_device(dev)
    assert (out.cpu() - ref).abs().max().item() < 0.05
