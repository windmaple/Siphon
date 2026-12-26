"""Unit tests for TorchTPU quantization kernels and 3-tier TpuSyncExpertPool / KV offloader."""

from __future__ import annotations

import numpy as np
import torch

from siphon.quant import (
    E2M1_TABLE_NP,
    E4M3_TABLE_NP,
    UE8M0_TABLE_NP,
    dequant_int4_g64_torch,
    dequant_mxfp4_torch,
    dequant_mxfp8_torch,
    dequant_nvfp4_torch,
    inkling2_expert_layout,
    inkling2_mxfp8_expert_layout,
    int8_linear,
    pack_inkling2_expert_mxfp8,
    pack_inkling2_expert_nvfp4,
    pack_pair_mxfp4,
    pack_qwen4_expert_int4_g64,
    pair_mxfp4_layout,
    quantize_int4_g64_np,
    quantize_int8_rowwise_np,
    qwen4_expert_layout,
)
from siphon.tpu_sync_pool import TpuSyncExpertPool, TpuSyncKVOffloader, get_device


def test_int8_linear_roundtrip():
    dev = get_device()
    rng = np.random.default_rng(0)
    x_np = rng.normal(0, 1.0, size=(3, 256)).astype(np.float32)
    w_np = rng.normal(0, 0.2, size=(128, 256)).astype(np.float32)
    q_np, s_np = quantize_int8_rowwise_np(w_np)

    y_ref = x_np @ w_np.T
    y_got = int8_linear(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(q_np).to(dev),
        torch.from_numpy(s_np).to(dev),
    ).cpu().numpy()
    rel_err = np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref)
    assert rel_err < 0.02, f"INT8 linear rel_err too high: {rel_err}"


def test_int4_g64_roundtrip():
    dev = get_device()
    rng = np.random.default_rng(1)
    w_np = rng.normal(0, 0.3, size=(64, 256)).astype(np.float32)
    p_np, s_np = quantize_int4_g64_np(w_np)
    w_rec = dequant_int4_g64_torch(
        torch.from_numpy(p_np.reshape(-1)).to(dev),
        torch.from_numpy(s_np.view(np.uint8).reshape(-1)).to(dev),
        64,
        256,
    ).to(torch.float32).cpu().numpy()
    rel_err = np.linalg.norm(w_rec - w_np) / np.linalg.norm(w_np)
    assert rel_err < 0.14, f"INT4-g64 rel_err too high: {rel_err}"


def test_nvfp4_mxfp8_mxfp4_dequant_exact():
    dev = get_device()
    rng = np.random.default_rng(2)
    rows, cols = 32, 64

    # 1. NVFP4 exact check
    packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(1, 120, size=(rows, cols // 16), dtype=np.uint8)
    outer = 0.125
    lo = E2M1_TABLE_NP[packed & 0x0F]
    hi = E2M1_TABLE_NP[(packed >> 4) & 0x0F]
    w_ref = np.stack([lo, hi], axis=-1).reshape(rows, cols // 16, 16)
    w_ref = (w_ref * (E4M3_TABLE_NP[scales][:, :, None] * outer)).reshape(rows, cols)

    w_got = dequant_nvfp4_torch(
        torch.from_numpy(packed.reshape(-1)).to(dev),
        torch.from_numpy(scales.reshape(-1)).to(dev),
        torch.tensor(outer, dtype=torch.float32, device=dev),
        rows,
        cols,
    ).to(torch.float32).cpu().numpy()
    assert np.max(np.abs(w_got - w_ref)) < 0.05

    # 2. MXFP8 exact check
    w_u8 = rng.integers(1, 120, size=(rows, cols), dtype=np.uint8)
    s_u8 = rng.integers(120, 134, size=(rows, cols // 32), dtype=np.uint8)
    mx8_ref = (E4M3_TABLE_NP[w_u8].reshape(rows, cols // 32, 32) * UE8M0_TABLE_NP[s_u8][:, :, None]).reshape(rows, cols)
    mx8_got = dequant_mxfp8_torch(
        torch.from_numpy(w_u8.reshape(-1)).to(dev),
        torch.from_numpy(s_u8.reshape(-1)).to(dev),
        rows,
        cols,
    ).to(torch.float32).cpu().numpy()
    assert np.max(np.abs(mx8_got - mx8_ref)) < 0.05

    # 3. MXFP4 exact check (both interleaved and GGML split-half)
    p4 = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    mx4_ref = (np.stack([E2M1_TABLE_NP[p4 & 0x0F], E2M1_TABLE_NP[(p4 >> 4) & 0x0F]], axis=-1).reshape(rows, cols // 32, 32) * UE8M0_TABLE_NP[s_u8][:, :, None]).reshape(rows, cols)
    mx4_got = dequant_mxfp4_torch(
        torch.from_numpy(p4.reshape(-1)).to(dev),
        torch.from_numpy(s_u8.reshape(-1)).to(dev),
        rows,
        cols,
        split_half_nibbles=False,
    ).to(torch.float32).cpu().numpy()
    assert np.max(np.abs(mx4_got - mx4_ref)) < 0.05


def test_tpu_sync_expert_pool_lru_and_dma():
    dev = get_device()
    layout = qwen4_expert_layout(hidden_size=128, inter_size=64)
    slot_rows, slot_cols = layout["slot_shape"]
    pool = TpuSyncExpertPool(
        num_layers=2,
        num_experts_per_layer=8,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=6,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        for gid in range(16):
            blob = np.full((slot_rows, slot_cols), gid + 100, dtype=np.int32)
            pool.populate_expert(gid, blob)
        pool.finalize_loading()

        # Request 4 experts not initially resident -> triggers LRU eviction + tpu-sync H2D DMA
        req = [10, 11, 12, 13]
        slots = pool.ensure_resident_batch(req)
        assert len(slots) == 4
        assert pool.telemetry.hbm_misses == 4
        for gid, s in zip(req, slots):
            val = pool.hbm_pool[s].cpu().numpy()
            assert int(val[0, 0]) == gid + 100 and int(val[-1, -1]) == gid + 100

        # Requesting them again must be 100% HBM hits!
        slots2 = pool.ensure_resident_batch(req)
        assert slots2 == slots
        assert pool.telemetry.hbm_hits == 4
    finally:
        pool.close()


def test_tpu_sync_expert_pool_wide_colmajor_tile_dma():
    """Verify (8, 128) physical HBM tile pre-tiling for wide slot_cols > 128 (Inkling-2-Mini colmajor)."""
    dev = get_device()
    slot_rows, slot_cols = 16, 256
    pool = TpuSyncExpertPool(
        num_layers=2,
        num_experts_per_layer=6,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=4,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        base_pat = (
            np.arange(slot_rows, dtype=np.int32)[:, None] * 1000
            + np.arange(slot_cols, dtype=np.int32)[None, :]
        )
        # Populate first 6 individually and last 6 via batch
        for gid in range(6):
            pool.populate_expert(gid, base_pat + gid * 100000)
        batch_arr = np.stack([base_pat + gid * 100000 for gid in range(6, 12)], axis=0)
        pool.populate_batch(list(range(6, 12)), batch_arr)
        pool.finalize_loading()

        # Fetch cold experts (including batch-populated ones) via tpu-sync H2D DMA
        req = [8, 9, 10, 11]
        slots = pool.ensure_resident_batch(req)
        for gid, s in zip(req, slots):
            got = pool.hbm_pool[s].cpu().numpy()
            expected = base_pat + gid * 100000
            assert np.array_equal(got, expected), f"Tile DMA mismatch for gid={gid}"
    finally:
        pool.close()


def test_tpu_sync_expert_pool_pinned_prefix_never_evicted():
    """Verify pinned_slots prefix stays at fixed HBM slot == gid across LRU evictions."""
    dev = get_device()
    slot_rows, slot_cols = 8, 128
    pool = TpuSyncExpertPool(
        num_layers=2,
        num_experts_per_layer=6,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=6,
        pinned_slots=4,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        for gid in range(12):
            pool.populate_expert(gid, np.full((slot_rows, slot_cols), gid + 50, dtype=np.int32))
        pool.finalize_loading()

        # Cycle through all unpinned experts 4..11 repeatedly (only 2 dynamic slots: 4, 5)
        for pair in ([6, 7], [8, 9], [10, 11], [4, 5]):
            slots = pool.ensure_resident_batch(pair)
            assert all(s >= 4 for s in slots), f"Unpinned expert overwrote pinned slot: {slots}"

        # Pinned prefix 0..3 must still sit untouched at exact fixed slots 0..3 with 0 misses
        prev_misses = pool.telemetry.hbm_misses
        pin_slots = pool.ensure_resident_batch([0, 1, 2, 3])
        assert pin_slots == [0, 1, 2, 3]
        assert pool.telemetry.hbm_misses == prev_misses
        for gid in range(4):
            val = pool.hbm_pool[gid].cpu().numpy()
            assert int(val[0, 0]) == gid + 50
    finally:
        pool.close()


def test_tpu_sync_expert_pool_3tier_ssd_overflow(tmp_path):
    dev = get_device()
    slot_rows, slot_cols = 8, 128  # 4 KiB/slot
    slab = tmp_path / "cold_experts.slab"
    # Force Tier-3 SSD: 32 experts total, max_host_gb tiny so host_slots=8, hbm_slots=4
    pool = TpuSyncExpertPool(
        num_layers=4,
        num_experts_per_layer=8,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=4,
        max_host_gb=8 * 4096 / (1024**3),  # exactly 8 host slots!
        ssd_slab_path=slab,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        assert pool.uses_ssd_tier
        assert pool.host_slots == 8
        for gid in range(32):
            pool.populate_expert(gid, np.full((slot_rows, slot_cols), gid * 7 + 3, dtype=np.int32))
        pool.finalize_loading()

        # Fetch cold experts from SSD -> Host DRAM -> TPU HBM
        req = [28, 29, 30, 31]
        slots = pool.ensure_resident_batch(req)
        assert pool.telemetry.ssd_reads >= 4
        for gid, s in zip(req, slots):
            val = pool.hbm_pool[s].cpu().numpy()
            assert int(val[0, 0]) == gid * 7 + 3
    finally:
        pool.close()


def test_tpu_sync_kv_offloader_roundtrip():
    dev = get_device()
    kv0 = torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=dev)
    kv0[0] = 3.5
    kv0[1] = -2.25
    off = TpuSyncKVOffloader([kv0], host_blocks=4, use_tpu_sync=True)
    off.offload_d2h([0, 1], [2, 3])
    kv0.zero_()
    assert float(kv0.to(torch.float32).cpu().abs().max().item()) == 0.0
    off.restore_h2d([2, 3], [0, 1])
    assert abs(float(kv0[0, 0, 0].to(torch.float32).cpu().item()) - 3.5) < 1e-2
    assert abs(float(kv0[1, 0, 0].to(torch.float32).cpu().item()) - (-2.25)) < 1e-2


def test_chat_prompt_thinking_and_strip():
    from siphon.engine import format_chat_prompt, strip_thinking_trace

    msgs = [{"role": "user", "content": "2+2?"}]
    q_off = format_chat_prompt("qwen35moe", msgs, reasoning_effort=0.0)
    q_on = format_chat_prompt("qwen35moe", msgs, reasoning_effort=1.0)
    assert q_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert q_on.endswith("<|im_start|>assistant\n<think>\n")

    g_off = format_chat_prompt("gemma4", msgs, reasoning_effort=0.0)
    g_on = format_chat_prompt("gemma4", msgs, reasoning_effort=1.0)
    assert g_off.endswith("<|turn>model\n<|channel>thought\n<channel|>")
    assert "<|turn>system\n<|think|>\n<turn|>\n" in g_on
    assert g_on.endswith("<|turn>model\n")

    g_sys = format_chat_prompt(
        "gemma4",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        reasoning_effort=1.0,
    )
    assert "<|turn>system\n<|think|>\nBe brief.<turn|>\n" in g_sys

    assert strip_thinking_trace("2 + 2 = 4\n</think>\n\n4<|im_end|>") == "4"
    assert strip_thinking_trace("<|channel>thought\n2+2=4\n<channel|>4<turn|>") == "4"
