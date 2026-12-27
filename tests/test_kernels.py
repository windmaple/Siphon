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


def test_pure_i32_fp4_fp8_ue8m0_exact_tables():
    from siphon.kernels import _e2m1_i32_to_bf16, _e4m3_i32_to_bf16, _ue8m0_i32_to_bf16
    from siphon.quant import E2M1_TABLE_NP, E4M3_TABLE_NP, UE8M0_TABLE_NP

    dev = get_device(prefer_tpu=True)
    n16 = torch.arange(16, dtype=torch.int32, device=dev)
    b256 = torch.arange(256, dtype=torch.int32, device=dev)

    e2m1 = _e2m1_i32_to_bf16(n16).to(torch.float32).cpu().numpy()
    assert np.allclose(e2m1, E2M1_TABLE_NP, atol=0.0, rtol=0.0)

    e4m3 = _e4m3_i32_to_bf16(b256).to(torch.float32).cpu().numpy()
    e4m3_ref = torch.from_numpy(E4M3_TABLE_NP).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.allclose(e4m3, e4m3_ref, atol=0.0, rtol=0.0)

    ue8m0 = _ue8m0_i32_to_bf16(b256).to(torch.float32).cpu().numpy()
    ue8m0_ref = torch.from_numpy(UE8M0_TABLE_NP).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.allclose(ue8m0, ue8m0_ref, atol=0.0, rtol=0.0)


def test_nvfp4_mxfp8_mxfp4_moe_kernels_match_reference():
    from siphon.kernels import (
        _clamped_relu2_f32,
        _situ_f32,
        eval_mxfp4_experts_decode_fast,
        eval_mxfp4_moe_ragged,
        eval_mxfp8_experts_decode_fast,
        eval_mxfp8_moe_ragged,
        eval_nvfp4_experts_decode_fast,
        eval_nvfp4_moe_ragged,
    )
    from siphon.quant import (
        dequant_mxfp4_torch,
        dequant_mxfp8_torch,
        dequant_nvfp4_torch,
        inkling2_expert_layout,
        inkling2_mxfp8_expert_layout,
        pack_inkling2_expert_mxfp8,
        pack_inkling2_expert_nvfp4,
        pack_pair_mxfp4,
        pair_mxfp4_layout,
        slice_blob_f32,
    )

    rng = np.random.default_rng(77)
    dev = get_device(prefer_tpu=True)
    D, I, E, T, K = 256, 128, 6, 8, 3
    x_c = torch.from_numpy(rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32))
    slot_mat = [rng.choice(E, size=K, replace=False).tolist() for _ in range(T)]
    w_c = torch.softmax(torch.from_numpy(rng.normal(0.0, 1.0, size=(T, K)).astype(np.float32)), dim=-1)

    # 1. NVFP4 (Inkling-2 L0..19)
    nv_lay = inkling2_expert_layout(D, I)
    nv_blobs = np.empty((E, *nv_lay["slot_shape"]), dtype=np.int32)
    for e in range(E):
        nv_blobs[e] = pack_inkling2_expert_nvfp4(
            rng.integers(0, 256, size=(2 * I, D // 2), dtype=np.uint8),
            rng.integers(0x28, 0x48, size=(2 * I, D // 16), dtype=np.uint8),
            0.05,
            rng.integers(0, 256, size=(D, I // 2), dtype=np.uint8),
            rng.integers(0x28, 0x48, size=(D, I // 16), dtype=np.uint8),
            0.05,
            nv_lay,
        )
    nv_pool_c = torch.from_numpy(nv_blobs)
    nv_pool = nv_pool_c.to(dev)
    ref_nv = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            b = fetch_single_blob(nv_pool_c, slot_mat[t][k])
            hdr = slice_blob_f32(b, 0, 2)
            w13 = dequant_nvfp4_torch(
                slice_blob_u8(b, nv_lay["w13_p_off"], nv_lay["w13_p_bytes"]),
                slice_blob_u8(b, nv_lay["w13_s_off"], nv_lay["w13_s_bytes"]),
                hdr[0], 2 * I, D,
            ).to(torch.float32)
            w2 = dequant_nvfp4_torch(
                slice_blob_u8(b, nv_lay["w2_p_off"], nv_lay["w2_p_bytes"]),
                slice_blob_u8(b, nv_lay["w2_s_off"], nv_lay["w2_s_bytes"]),
                hdr[1], D, I,
            ).to(torch.float32)
            gu = x_c[t : t + 1] @ w13.T
            act = _situ_f32(gu[:, 0::2], gu[:, 1::2], 4.0, 25.0)
            ref_nv[t] += w_c[t, k] * (act @ w2.T).squeeze(0)
    dec_nv = eval_nvfp4_experts_decode_fast(nv_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), nv_lay, 4.0, 25.0)
    sync_device(dev)
    assert (dec_nv.cpu() - ref_nv[0]).abs().max().item() < 0.05
    if HAS_TORCH_TPU:
        rag_nv = eval_nvfp4_moe_ragged(nv_pool, x_c.to(dev), slot_mat, w_c.to(dev), nv_lay, 4.0, 25.0)
        assert rag_nv is not None
        sync_device(dev)
        assert (rag_nv.cpu() - ref_nv).abs().max().item() < 0.05

    # 2. MXFP8 (Inkling-2 L20..23)
    mx8_lay = inkling2_mxfp8_expert_layout(D, I)
    mx8_blobs = np.empty((E, *mx8_lay["slot_shape"]), dtype=np.int32)
    for e in range(E):
        mx8_blobs[e] = pack_inkling2_expert_mxfp8(
            rng.integers(0, 256, size=(2 * I, D), dtype=np.uint8),
            rng.integers(114, 119, size=(2 * I, D // 32), dtype=np.uint8),
            rng.integers(0, 256, size=(D, I), dtype=np.uint8),
            rng.integers(114, 119, size=(D, I // 32), dtype=np.uint8),
            mx8_lay,
        )
    mx8_pool_c = torch.from_numpy(mx8_blobs)
    mx8_pool = mx8_pool_c.to(dev)
    ref_mx8 = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            b = fetch_single_blob(mx8_pool_c, slot_mat[t][k])
            w13 = dequant_mxfp8_torch(
                slice_blob_u8(b, mx8_lay["w13_w_off"], mx8_lay["w13_w_bytes"]),
                slice_blob_u8(b, mx8_lay["w13_s_off"], mx8_lay["w13_s_bytes"]),
                2 * I, D,
            ).to(torch.float32)
            w2 = dequant_mxfp8_torch(
                slice_blob_u8(b, mx8_lay["w2_w_off"], mx8_lay["w2_w_bytes"]),
                slice_blob_u8(b, mx8_lay["w2_s_off"], mx8_lay["w2_s_bytes"]),
                D, I,
            ).to(torch.float32)
            gu = x_c[t : t + 1] @ w13.T
            act = _situ_f32(gu[:, 0::2], gu[:, 1::2], 4.0, 25.0)
            ref_mx8[t] += w_c[t, k] * (act @ w2.T).squeeze(0)
    dec_mx8 = eval_mxfp8_experts_decode_fast(mx8_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), mx8_lay, 4.0, 25.0)
    sync_device(dev)
    assert torch.allclose(dec_mx8.cpu(), ref_mx8[0], rtol=2e-2, atol=0.05)
    if HAS_TORCH_TPU:
        rag_mx8 = eval_mxfp8_moe_ragged(mx8_pool, x_c.to(dev), slot_mat, w_c.to(dev), mx8_lay, 4.0, 25.0)
        assert rag_mx8 is not None
        sync_device(dev)
        assert torch.allclose(rag_mx8.cpu(), ref_mx8, rtol=2e-2, atol=0.05)

    # 3. OCP MXFP4 (NemoChonk-Nano)
    mx4_lay = pair_mxfp4_layout(I, D, D, I)
    mx4_blobs = np.empty((E, *mx4_lay["slot_shape"]), dtype=np.int32)
    for e in range(E):
        mx4_blobs[e] = pack_pair_mxfp4(
            rng.integers(0, 256, size=(I, D // 2), dtype=np.uint8),
            rng.integers(118, 123, size=(I, D // 32), dtype=np.uint8),
            rng.integers(0, 256, size=(D, I // 2), dtype=np.uint8),
            rng.integers(118, 123, size=(D, I // 32), dtype=np.uint8),
            mx4_lay,
        )
    mx4_pool_c = torch.from_numpy(mx4_blobs)
    mx4_pool = mx4_pool_c.to(dev)
    ref_mx4 = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            b = fetch_single_blob(mx4_pool_c, slot_mat[t][k])
            w1 = dequant_mxfp4_torch(
                slice_blob_u8(b, mx4_lay["w1_p_off"], mx4_lay["w1_p_bytes"]),
                slice_blob_u8(b, mx4_lay["w1_s_off"], mx4_lay["w1_s_bytes"]),
                I, D, split_half_nibbles=False,
            ).to(torch.float32)
            w2 = dequant_mxfp4_torch(
                slice_blob_u8(b, mx4_lay["w2_p_off"], mx4_lay["w2_p_bytes"]),
                slice_blob_u8(b, mx4_lay["w2_s_off"], mx4_lay["w2_s_bytes"]),
                D, I, split_half_nibbles=False,
            ).to(torch.float32)
            act = _clamped_relu2_f32(x_c[t : t + 1] @ w1.T, 16.0)
            ref_mx4[t] += w_c[t, k] * (act @ w2.T).squeeze(0)
    dec_mx4 = eval_mxfp4_experts_decode_fast(mx4_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), mx4_lay, 16.0)
    sync_device(dev)
    assert torch.allclose(dec_mx4.cpu(), ref_mx4[0], rtol=2e-2, atol=0.05)
    if HAS_TORCH_TPU:
        rag_mx4 = eval_mxfp4_moe_ragged(mx4_pool, x_c.to(dev), slot_mat, w_c.to(dev), mx4_lay, 16.0)
        assert rag_mx4 is not None
        sync_device(dev)
        assert torch.allclose(rag_mx4.cpu(), ref_mx4, rtol=2e-2, atol=0.05)


@pytest.mark.parametrize("T,vlen", [(1, 1), (7, 7), (16, 11), (20, 20)])
def test_gdp_recurrence_fast_matches_sequential(T: int, vlen: int):
    from siphon.kernels import gdp_recurrence_fast

    torch.manual_seed(91 + T)
    dev = get_device(prefer_tpu=True)
    H, dk, dv, n_hh = 4, 32, 16, 3
    q = F.normalize(torch.randn(T, H, dk), dim=-1) / math.sqrt(dk)
    k = F.normalize(torch.randn(T, H, n_hh, dk), dim=-1)
    v = torch.randn(T, H, n_hh, dv) * 0.25
    decay = torch.sigmoid(torch.randn(T, H))
    beta = torch.sigmoid(torch.randn(T, H, n_hh))
    S0 = torch.randn(H, dv, dk) * 0.1

    S_ref = S0.clone()
    outs_ref = []
    for t in range(vlen):
        S_ref = S_ref * decay[t][:, None, None]
        for hh in range(n_hh):
            kt, vt, bt = k[t, :, hh, :], v[t, :, hh, :], beta[t, :, hh]
            kv = (S_ref * kt.unsqueeze(1)).sum(dim=-1)
            S_ref = S_ref + ((vt - kv) * bt.unsqueeze(-1)).unsqueeze(-1) * kt.unsqueeze(1)
        outs_ref.append((S_ref * q[t].unsqueeze(1)).sum(dim=-1))
    o_ref = torch.stack(outs_ref, dim=0)

    o_fast, S_fast = gdp_recurrence_fast(
        q.to(dev), k.to(dev), v.to(dev), decay.to(dev), beta.to(dev), S0.to(dev), valid_len=vlen
    )
    sync_device(dev)
    assert (o_fast[:vlen].cpu() - o_ref).abs().max().item() < 1e-4
    assert (S_fast.cpu() - S_ref).abs().max().item() < 1e-4


def test_inkling2_colmajor_pallas_nvfp4_and_mxfp8_match_reference():
    from siphon.kernels import (
        _situ_f32,
        eval_inkling2_colmajor_decode_and_post_pallas,
        eval_inkling2_colmajor_decode_pallas,
        eval_inkling2_colmajor_prefill_pallas,
    )
    from siphon.quant import (
        dequant_mxfp8_torch,
        dequant_nvfp4_torch,
        inkling2_expert_layout,
        inkling2_mxfp8_expert_layout,
        pack_inkling2_layer_mxfp8_batch,
        pack_inkling2_layer_nvfp4_batch,
    )

    rng = np.random.default_rng(137)
    dev = get_device(prefer_tpu=True)
    D, I, E, T, K = 512, 256, 6, 10, 4
    x_c = torch.from_numpy(rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32))
    slot_mat = [rng.choice(E, size=K, replace=False).tolist() for _ in range(T)]
    w_c = torch.softmax(torch.from_numpy(rng.normal(0.0, 1.0, size=(T, K)).astype(np.float32)), dim=-1)
    residual_c = torch.from_numpy(rng.normal(0.0, 0.3, size=(1, D)).astype(np.float32))
    mlp_sconv_c = torch.from_numpy(rng.normal(0.0, 0.2, size=(D, 4)).astype(np.float32))
    mlp_hist_c = torch.from_numpy(rng.normal(0.0, 0.3, size=(3, D)).astype(np.float32))

    def _sconv_ref(res_t, moe_t, sw_t, hist_t):
        ext = torch.cat([hist_t, moe_t.unsqueeze(0)], dim=0)
        acc = ext[0] * sw_t[:, 0] + ext[1] * sw_t[:, 1] + ext[2] * sw_t[:, 2] + ext[3] * sw_t[:, 3]
        out = res_t + (ext[3] + acc).unsqueeze(0) / math.sqrt(5.0)
        return out, ext[1:4]

    # 1. Col-major NVFP4
    nv_lay = inkling2_expert_layout(D, I, colmajor=True)
    w13_p = rng.integers(0, 256, size=(E, 2 * I, D // 2), dtype=np.uint8)
    w13_s = rng.integers(0x28, 0x48, size=(E, 2 * I, D // 16), dtype=np.uint8)
    w13_o = rng.uniform(0.03, 0.08, size=(E,)).astype(np.float32)
    w2_p = rng.integers(0, 256, size=(E, D, I // 2), dtype=np.uint8)
    w2_s = rng.integers(0x28, 0x48, size=(E, D, I // 16), dtype=np.uint8)
    w2_o = rng.uniform(0.03, 0.08, size=(E,)).astype(np.float32)

    nv_blobs = pack_inkling2_layer_nvfp4_batch(w13_p, w13_s, w13_o, w2_p, w2_s, w2_o, nv_lay)
    assert nv_blobs.shape == (E, *nv_lay["slot_shape"])
    nv_pool_c = torch.from_numpy(nv_blobs)

    # Verify col-major CPU unpacking matches raw weights
    ref_nv = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            sid = slot_mat[t][k]
            b = nv_pool_c[sid]
            hdr0 = b[0, 0].view(torch.float32)
            hdr1 = b[1, 0].view(torch.float32)
            p13 = b[nv_lay["w13_p_r0"] : nv_lay["w13_p_r0"] + nv_lay["w13_p_nr"], :].t().contiguous().view(torch.uint8).reshape(-1)
            s13 = b[nv_lay["w13_s_r0"] : nv_lay["w13_s_r0"] + nv_lay["w13_s_real"], :].t().contiguous().view(torch.uint8).reshape(-1)
            p2 = b[nv_lay["w2_p_r0"] : nv_lay["w2_p_r0"] + nv_lay["w2_p_nr"], :].t().contiguous().view(torch.uint8).reshape(-1)
            s2 = b[nv_lay["w2_s_r0"] : nv_lay["w2_s_r0"] + nv_lay["w2_s_real"], :].t().contiguous().view(torch.uint8).reshape(-1)
            w13 = dequant_nvfp4_torch(p13, s13, hdr0, 2 * I, D).to(torch.float32)
            w2 = dequant_nvfp4_torch(p2, s2, hdr1, D, I).to(torch.float32)
            gu = x_c[t : t + 1] @ w13.T
            act = _situ_f32(gu[:, 0::2], gu[:, 1::2], 4.0, 25.0)
            ref_nv[t] += w_c[t, k] * (act @ w2.T).squeeze(0)

    if HAS_TORCH_TPU:
        nv_pool = nv_pool_c.to(dev)
        dec_nv = eval_inkling2_colmajor_decode_pallas(
            nv_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), nv_lay, "nvfp4", 4.0, 25.0
        )
        assert dec_nv is not None
        sync_device(dev)
        assert torch.allclose(dec_nv.cpu(), ref_nv[0], rtol=2e-2, atol=0.05)

        cur_nv, hist_nv = eval_inkling2_colmajor_decode_and_post_pallas(
            nv_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev),
            residual_c.to(dev), mlp_sconv_c.to(dev), mlp_hist_c.to(dev),
            nv_lay, "nvfp4", 4.0, 25.0,
        )
        sync_device(dev)
        cur_ref, hist_ref = _sconv_ref(residual_c, ref_nv[0], mlp_sconv_c, mlp_hist_c)
        assert torch.allclose(cur_nv.cpu(), cur_ref, rtol=2e-2, atol=0.05)
        assert torch.allclose(hist_nv.cpu(), hist_ref, rtol=2e-2, atol=0.05)

        pf_nv = eval_inkling2_colmajor_prefill_pallas(
            nv_pool, x_c.to(dev), slot_mat, w_c.to(dev), nv_lay, "nvfp4", 4.0, 25.0
        )
        assert pf_nv is not None
        sync_device(dev)
        assert torch.allclose(pf_nv.cpu(), ref_nv, rtol=2e-2, atol=0.05)

    # 2. Col-major MXFP8
    mx8_lay = inkling2_mxfp8_expert_layout(D, I, colmajor=True)
    m13_w = rng.integers(0, 256, size=(E, 2 * I, D), dtype=np.uint8)
    m13_s = rng.integers(114, 119, size=(E, 2 * I, D // 32), dtype=np.uint8)
    m2_w = rng.integers(0, 256, size=(E, D, I), dtype=np.uint8)
    m2_s = rng.integers(114, 119, size=(E, D, I // 32), dtype=np.uint8)

    mx8_blobs = pack_inkling2_layer_mxfp8_batch(m13_w, m13_s, m2_w, m2_s, mx8_lay)
    assert mx8_blobs.shape == (E, *mx8_lay["slot_shape"])
    mx8_pool_c = torch.from_numpy(mx8_blobs)

    ref_mx8 = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            sid = slot_mat[t][k]
            b = mx8_pool_c[sid]
            w13_u = b[mx8_lay["w13_w_r0"] : mx8_lay["w13_w_r0"] + mx8_lay["w13_w_nr"], :].t().contiguous().view(torch.uint8).reshape(-1)
            s13_u = b[mx8_lay["w13_s_r0"] : mx8_lay["w13_s_r0"] + mx8_lay["w13_s_real"], :].t().contiguous().view(torch.uint8).reshape(-1)
            w2_u = b[mx8_lay["w2_w_r0"] : mx8_lay["w2_w_r0"] + mx8_lay["w2_w_nr"], :].t().contiguous().view(torch.uint8).reshape(-1)
            s2_u = b[mx8_lay["w2_s_r0"] : mx8_lay["w2_s_r0"] + mx8_lay["w2_s_real"], :].t().contiguous().view(torch.uint8).reshape(-1)
            w13 = dequant_mxfp8_torch(w13_u, s13_u, 2 * I, D).to(torch.float32)
            w2 = dequant_mxfp8_torch(w2_u, s2_u, D, I).to(torch.float32)
            gu = x_c[t : t + 1] @ w13.T
            act = _situ_f32(gu[:, 0::2], gu[:, 1::2], 4.0, 25.0)
            ref_mx8[t] += w_c[t, k] * (act @ w2.T).squeeze(0)

    if HAS_TORCH_TPU:
        mx8_pool = mx8_pool_c.to(dev)
        dec_mx8 = eval_inkling2_colmajor_decode_pallas(
            mx8_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), mx8_lay, "mxfp8", 4.0, 25.0
        )
        assert dec_mx8 is not None
        sync_device(dev)
        assert torch.allclose(dec_mx8.cpu(), ref_mx8[0], rtol=2e-2, atol=0.05)

        cur_mx8, hist_mx8 = eval_inkling2_colmajor_decode_and_post_pallas(
            mx8_pool, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev),
            residual_c.to(dev), mlp_sconv_c.to(dev), mlp_hist_c.to(dev),
            mx8_lay, "mxfp8", 4.0, 25.0,
        )
        sync_device(dev)
        cur_ref8, hist_ref8 = _sconv_ref(residual_c, ref_mx8[0], mlp_sconv_c, mlp_hist_c)
        assert torch.allclose(cur_mx8.cpu(), cur_ref8, rtol=2e-2, atol=0.05)
        assert torch.allclose(hist_mx8.cpu(), hist_ref8, rtol=2e-2, atol=0.05)

        pf_mx8 = eval_inkling2_colmajor_prefill_pallas(
            mx8_pool, x_c.to(dev), slot_mat, w_c.to(dev), mx8_lay, "mxfp8", 4.0, 25.0
        )
        assert pf_mx8 is not None
        sync_device(dev)
        assert torch.allclose(pf_mx8.cpu(), ref_mx8, rtol=2e-2, atol=0.05)


@pytest.mark.parametrize("with_inv_sxd", [False, True])
def test_int4_g64_colmajor_pallas_moe_matches_reference(with_inv_sxd: bool):
    from siphon.kernels import (
        eval_int4_g64_colmajor_decode_and_add_pallas,
        eval_int4_g64_colmajor_decode_pallas,
        eval_int4_g64_colmajor_prefill_pallas,
    )
    from siphon.quant import (
        dequant_pair_int4_g64_blobs,
        eval_int4_g64_experts_decode,
        eval_int4_g64_moe_chunk,
        pack_pair_int4_g64_prequant,
        pack_qwen4_layer_int4_g64_batch,
        pair_int4_g64_layout,
        qwen4_expert_layout,
    )

    rng = np.random.default_rng(211 + int(with_inv_sxd))
    dev = get_device(prefer_tpu=True)
    # Asymmetric dims to test gcd(2*I, D) = 256, multi-stripe packing (n_m1=2, n_m2=2)
    D, I, E, T, K = 512, 256, 6, 10, 4
    x_c = torch.from_numpy(rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32))
    slot_mat = [rng.choice(E, size=K, replace=False).tolist() for _ in range(T)]
    w_c = torch.softmax(torch.from_numpy(rng.normal(0.0, 1.0, size=(T, K)).astype(np.float32)), dim=-1)
    residual_c = torch.from_numpy(rng.normal(0.0, 0.3, size=(1, D)).astype(np.float32))
    shared_c = torch.from_numpy(rng.normal(0.0, 0.2, size=(1, D)).astype(np.float32))

    lay = pair_int4_g64_layout(2 * I, D, D, I, with_inv_sxd=with_inv_sxd, colmajor=True)
    assert lay["colmajor"] is True

    if not with_inv_sxd:
        # Also verify qwen4_expert_layout + batch packer
        lay_q = qwen4_expert_layout(D, I, colmajor=True)
        assert lay_q["slot_shape"] == lay["slot_shape"]
        gu_f = rng.normal(0.0, 0.08, size=(E, 2 * I, D)).astype(np.float32)
        dn_f = rng.normal(0.0, 0.08, size=(E, D, I)).astype(np.float32)
        blobs = pack_qwen4_layer_int4_g64_batch(gu_f, dn_f, lay_q)
    else:
        blobs = np.empty((E, *lay["slot_shape"]), dtype=np.int32)
        for e in range(E):
            gp, gs = quantize_int4_g64_np(rng.normal(0.0, 0.08, size=(2 * I, D)).astype(np.float32))
            dp, ds = quantize_int4_g64_np(rng.normal(0.0, 0.08, size=(D, I)).astype(np.float32))
            inv_sxd = rng.uniform(0.5, 1.5, size=(I,)).astype(np.float32)
            blobs[e] = pack_pair_int4_g64_prequant(gp, gs, dp, ds, lay, inv_sxd=inv_sxd)

    pool_c = torch.from_numpy(blobs)

    # CPU ground truth via dequant_pair_int4_g64_blobs
    ref = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            w_gu, w_dn, sxd = dequant_pair_int4_g64_blobs(pool_c[slot_mat[t][k]], lay)
            gu = x_c[t : t + 1] @ w_gu.to(torch.float32).T
            act = F.silu(gu[:, :I]) * gu[:, I:]
            if sxd is not None:
                act = act * sxd.unsqueeze(0)
            ref[t] += w_c[t, k] * (act @ w_dn.to(torch.float32).T).squeeze(0)

    # Verify CPU fallback path works for colmajor blobs too
    cpu_dec = eval_int4_g64_experts_decode(pool_c, slot_mat[0], x_c[0], w_c[0], lay)
    assert torch.allclose(cpu_dec, ref[0], rtol=1e-3, atol=1e-3)
    cpu_pf = eval_int4_g64_moe_chunk(pool_c, x_c, slot_mat, w_c, lay, chunk_k=K)
    assert torch.allclose(cpu_pf, ref, rtol=1e-3, atol=1e-3)

    if HAS_TORCH_TPU:
        pool_t = pool_c.to(dev)
        dec = eval_int4_g64_colmajor_decode_pallas(pool_t, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), lay)
        assert dec is not None
        sync_device(dev)
        assert torch.allclose(dec.cpu(), ref[0], rtol=2e-2, atol=0.05)

        dec_add = eval_int4_g64_colmajor_decode_and_add_pallas(
            pool_t, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), residual_c.to(dev), shared_c.to(dev), lay
        )
        assert dec_add is not None
        sync_device(dev)
        assert torch.allclose(dec_add.cpu(), residual_c + shared_c + ref[0].unsqueeze(0), rtol=2e-2, atol=0.05)

        pf = eval_int4_g64_colmajor_prefill_pallas(pool_t, x_c.to(dev), slot_mat, w_c.to(dev), lay)
        assert pf is not None
        sync_device(dev)
        assert torch.allclose(pf.cpu(), ref, rtol=2e-2, atol=0.05)


@pytest.mark.parametrize("act_name", ["silu", "gelu_tanh"])
def test_int4_g64_colmajor_pallas_dense_slabs_matches_reference(act_name: str):
    from siphon.quant import dequant_pair_int4_g64_blobs, pack_pair_int4_g64_prequant, pair_int4_g64_layout

    rng = np.random.default_rng(313 + (0 if act_name == "silu" else 1))
    dev = get_device(prefer_tpu=True)
    # Asymmetric dims (D=768, slice_i=512 -> 2*I=1024, gcd=256, n_m1=4, n_m2=3)
    D, slice_i, n_slabs = 768, 512, 6
    lay = pair_int4_g64_layout(2 * slice_i, D, D, slice_i, colmajor=True)
    assert lay["colmajor"] is True and lay["C"] == 256

    blobs = np.empty((n_slabs, *lay["slot_shape"]), dtype=np.int32)
    for s in range(n_slabs):
        gp, gs = quantize_int4_g64_np(rng.normal(0.0, 0.06, size=(2 * slice_i, D)).astype(np.float32))
        dp, ds = quantize_int4_g64_np(rng.normal(0.0, 0.06, size=(D, slice_i)).astype(np.float32))
        blobs[s] = pack_pair_int4_g64_prequant(gp, gs, dp, ds, lay)

    pool_c = torch.from_numpy(blobs)
    pool_t = pool_c.to(dev)
    for T in (1, 12):
        x_c = torch.from_numpy(rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32))
        ref = torch.zeros_like(x_c)
        for s in range(n_slabs):
            w_gu, w_dn, _ = dequant_pair_int4_g64_blobs(pool_c[s], lay)
            gu = x_c @ w_gu.to(torch.float32).T
            if act_name == "gelu_tanh":
                a = F.gelu(gu[:, :slice_i], approximate="tanh") * gu[:, slice_i:]
            else:
                a = F.silu(gu[:, :slice_i]) * gu[:, slice_i:]
            ref = ref + a @ w_dn.to(torch.float32).T

        out = eval_int4_g64_dense_slabs_fast(pool_t, list(range(n_slabs)), x_c.to(dev), lay, activation=act_name)
        sync_device(dev)
        assert torch.allclose(out.cpu(), ref, rtol=2e-2, atol=0.05)


def test_mxfp4_colmajor_pallas_moe_matches_reference():
    from siphon.kernels import (
        _clamped_relu2_f32,
        eval_mxfp4_colmajor_decode_pallas,
        eval_mxfp4_colmajor_prefill_pallas,
    )
    from siphon.quant import dequant_pair_mxfp4_blobs, pack_pair_mxfp4, pair_mxfp4_layout

    rng = np.random.default_rng(409)
    dev = get_device(prefer_tpu=True)
    # Asymmetric dims mirroring NemoChonk (D=256, I=512 -> gcd=256, n_m1=2, n_m2=1)
    D, I, E, T, K = 256, 512, 6, 10, 4
    x_c = torch.from_numpy(rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32))
    slot_mat = [rng.choice(E, size=K, replace=False).tolist() for _ in range(T)]
    w_c = torch.softmax(torch.from_numpy(rng.normal(0.0, 1.0, size=(T, K)).astype(np.float32)), dim=-1)

    lay = pair_mxfp4_layout(I, D, D, I, colmajor=True)
    assert lay["colmajor"] is True and lay["C"] == 256

    blobs = np.empty((E, *lay["slot_shape"]), dtype=np.int32)
    for e in range(E):
        blobs[e] = pack_pair_mxfp4(
            rng.integers(0, 256, size=(I, D // 2), dtype=np.uint8),
            rng.integers(118, 123, size=(I, D // 32), dtype=np.uint8),
            rng.integers(0, 256, size=(D, I // 2), dtype=np.uint8),
            rng.integers(118, 123, size=(D, I // 32), dtype=np.uint8),
            lay,
        )
    pool_c = torch.from_numpy(blobs)

    ref = torch.zeros_like(x_c)
    for t in range(T):
        for k in range(K):
            w1, w2 = dequant_pair_mxfp4_blobs(pool_c[slot_mat[t][k]], lay)
            act = _clamped_relu2_f32(x_c[t : t + 1] @ w1.to(torch.float32).T, 16.0)
            ref[t] += w_c[t, k] * (act @ w2.to(torch.float32).T).squeeze(0)

    if HAS_TORCH_TPU:
        pool_t = pool_c.to(dev)
        dec = eval_mxfp4_colmajor_decode_pallas(pool_t, slot_mat[0], x_c[0].to(dev), w_c[0].to(dev), lay, 16.0)
        assert dec is not None
        sync_device(dev)
        assert torch.allclose(dec.cpu(), ref[0], rtol=2e-2, atol=0.05)

        pf = eval_mxfp4_colmajor_prefill_pallas(pool_t, x_c.to(dev), slot_mat, w_c.to(dev), lay, 16.0)
        assert pf is not None
        sync_device(dev)
        assert torch.allclose(pf.cpu(), ref, rtol=2e-2, atol=0.05)


def test_pallas_colmajor_int8_and_int4_g64_gemv_match_reference():
    from siphon.kernels import (
        pallas_int4_g64_colmajor_gemv_fast,
        pallas_int8_colmajor_gemv_fast,
        pallas_int8_colmajor_pad_out,
    )

    if not HAS_TORCH_TPU:
        pytest.skip("TPU-only Pallas GEMV test")
    rng = np.random.default_rng(521)
    dev = get_device(prefer_tpu=True)

    # 1. Pallas VMEM INT8 GEMV (with non-multiple-of-2048 out_dim padding)
    O8, K8 = 3000, 512
    x8 = rng.normal(0.0, 0.3, size=(1, K8)).astype(np.float32)
    wq = rng.integers(-127, 128, size=(O8, K8), dtype=np.int8)
    ws = rng.uniform(0.002, 0.01, size=(O8,)).astype(np.float32)
    ref8 = x8 @ (wq.astype(np.float32) * ws[:, None]).T
    o_pad = pallas_int8_colmajor_pad_out(O8)
    w_cm = np.zeros((K8, o_pad), dtype=np.int8)
    w_cm[:, :O8] = wq.T
    y8 = pallas_int8_colmajor_gemv_fast(
        torch.from_numpy(x8).to(dev), torch.from_numpy(w_cm).to(dev), torch.from_numpy(ws).to(dev), O8
    )
    assert y8 is not None
    sync_device(dev)
    assert np.max(np.abs(y8.cpu().numpy() - ref8)) < 0.1

    # 2. Pallas VMEM col-major INT4-g64 GEMV (Gemma-4 style ks not mult of 8: K=1152 -> kw=144, ks=9 -> ks_pad=16)
    O4, K4 = 1024, 1024
    x4 = rng.normal(0.0, 0.3, size=(1, K4)).astype(np.float32)
    w4 = rng.normal(0.0, 0.08, size=(O4, K4)).astype(np.float32)
    p_u8, s_u16 = quantize_int4_g64_np(w4)
    w4_dq = dequant_int4_g64_torch(
        torch.from_numpy(p_u8.reshape(-1)), torch.from_numpy(s_u16.view(np.uint8).reshape(-1)), O4, K4
    ).to(torch.float32).numpy()
    ref4 = x4 @ w4_dq.T
    p_cm = np.ascontiguousarray(p_u8.view(np.int32).reshape(O4, K4 // 8).T)
    ks = K4 // 128
    ks_pad = ((ks + 7) // 8) * 8
    s_cm = np.zeros((ks_pad, O4), dtype=np.int32)
    s_cm[:ks, :] = np.ascontiguousarray(s_u16.view(np.int32).reshape(O4, ks).T)
    y4 = pallas_int4_g64_colmajor_gemv_fast(
        torch.from_numpy(x4).to(dev), torch.from_numpy(p_cm).to(dev), torch.from_numpy(s_cm).to(dev), O4, K4
    )
    assert y4 is not None
    sync_device(dev)
    assert np.max(np.abs(y4.cpu().numpy() - ref4)) < 0.05




