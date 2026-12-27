"""Quantization pack / dequantization kernels for Siphon (TorchTPU + NumPy).

Supports:
  - INT8 per-row symmetric quantization for dense trunk linear layers on TorchTPU.
  - INT4-g64 (signed 4-bit packed nibbles + BF16 group-64 scales) for compact
    expert packing across TPU HBM, tpu-sync Host DRAM, and SSD cold slabs.
  - NVFP4 (FP4 E2M1 packed nibbles + FP8 E4M3FN group-16 scales + per-matrix outer scale),
    matching thinkingmachines/Inkling-2-Mini (L0..19) and Muse-Glimmer NVFP4 losslessly.
  - MXFP8 (FP8 E4M3FN weights + UE8M0 group-32 scales), matching Inkling-2-Mini (L20..23).
  - MXFP4 (FP4 E2M1 packed nibbles + UE8M0 group-32 scales), matching Mistral 5
    NemoChonk Nano and Qwen3.6 MXFP4 natively.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch

# 16-entry FP4 E2M1 lookup table (nibble bits: [sign(1) | exp(2) | mant(1)])
E2M1_TABLE_NP = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _build_e4m3_lut_np() -> np.ndarray:
    """Build 256-entry FP8 E4M3FN lookup table matching NVIDIA/OCP E4M3FN."""
    lut = np.zeros(256, dtype=np.float32)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = 0.0  # NaN -> safe zero
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[bits] = sign * val
    return lut


E4M3_TABLE_NP = _build_e4m3_lut_np()


def _build_ue8m0_lut_np() -> np.ndarray:
    """Build 256-entry UE8M0 power-of-two scale table (float32 bits = e << 23)."""
    lut = np.zeros(256, dtype=np.float32)
    for e in range(1, 255):
        lut[e] = np.ldexp(1.0, e - 127)
    return lut


UE8M0_TABLE_NP = _build_ue8m0_lut_np()


def align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def slice_blob_u8(blob_i32: torch.Tensor, byte_off: int, byte_len: int) -> torch.Tensor:
    """Safely extract [..., byte_off : byte_off + byte_len] as uint8 from [..., rows, 128] int32 TorchTPU slot.

    Supports both 2D [rows, 128] and 3D [K, rows, 128] blobs.
    All layout offsets are 512-byte (1 row = 128 int32) aligned so slicing happens strictly
    along the row dimension, avoiding cross-row reshape-slice views in TorchTPU.
    """
    assert byte_off % 512 == 0, f"byte_off={byte_off} must be 512-byte row aligned"
    r0 = byte_off // 512
    n_rows = (byte_len + 511) // 512
    if blob_i32.ndim == 2:
        sub_2d = blob_i32[r0 : r0 + n_rows].clone()  # [n_rows, 128] int32
        if byte_len == n_rows * 512:
            return sub_2d.view(torch.uint8).reshape(-1)
        n_words = (byte_len + 3) // 4
        idx = torch.arange(n_words, dtype=torch.long, device=blob_i32.device)
        sub_u8 = sub_2d.reshape(-1).index_select(0, idx).view(torch.uint8)
        return sub_u8 if sub_u8.numel() == byte_len else sub_u8[:byte_len].clone()
    elif blob_i32.ndim == 3:
        k = blob_i32.shape[0]
        sub_3d = blob_i32[:, r0 : r0 + n_rows, :].clone()  # [K, n_rows, 128] int32
        if byte_len == n_rows * 512:
            return sub_3d.view(torch.uint8).reshape(k, -1)
        n_words = (byte_len + 3) // 4
        idx = torch.arange(n_words, dtype=torch.long, device=blob_i32.device)
        sub_u8 = sub_3d.reshape(k, -1).index_select(1, idx).view(torch.uint8)
        return sub_u8 if sub_u8.shape[-1] == byte_len else sub_u8[:, :byte_len].clone()
    raise ValueError(f"Expected 2D or 3D blob, got shape {tuple(blob_i32.shape)}")


def slice_blob_f32(blob_i32: torch.Tensor, word_off: int, count: int) -> torch.Tensor:
    """Safely extract `count` float32 scalars from row 0 of [rows, 128] or [K, rows, 128] int32 on TorchTPU."""
    assert word_off + count <= 128
    if blob_i32.ndim == 2:
        return blob_i32[0, word_off : word_off + count].clone().view(torch.float32)
    elif blob_i32.ndim == 3:
        return blob_i32[:, 0, word_off : word_off + count].clone().view(torch.float32)
    raise ValueError(f"Expected 2D or 3D blob, got shape {tuple(blob_i32.shape)}")


def bf16_matmul_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matmul respecting SIPHON_PRECISION (`fast`: single-pass BF16 MXU; `parity`: IEEE FP32)."""
    from siphon.kernels import is_fast_mode

    if is_fast_mode() and a.device.type == "tpu":
        return torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).to(torch.float32)
    return torch.matmul(a.to(torch.float32), b.to(torch.float32))


def bf16_einsum_f32(equation: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Einsum respecting SIPHON_PRECISION (`fast`: single-pass BF16 MXU; `parity`: IEEE FP32)."""
    from siphon.kernels import is_fast_mode

    if is_fast_mode() and a.device.type == "tpu":
        return torch.einsum(equation, a.to(torch.bfloat16), b.to(torch.bfloat16)).to(torch.float32)
    return torch.einsum(equation, a.to(torch.float32), b.to(torch.float32))


def fetch_single_blob(hbm_pool: torch.Tensor, sid: int) -> torch.Tensor:
    """Fetch a single slot [rows, 128] via dynamic index_select (avoids per-sid XLA recompilation)."""
    idx = torch.tensor([int(sid)], dtype=torch.long, device=hbm_pool.device)
    return hbm_pool.index_select(0, idx).squeeze(0)


def dequant_pair_int4_g64_blobs(
    blobs: torch.Tensor, layout: dict
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Unpack `[..., slot_rows, slot_cols]` INT4-g64 blobs (row-major or col-major) -> `(gu, dn, inv_sxd)`."""
    squeeze_0 = blobs.ndim == 2
    if squeeze_0:
        blobs = blobs.unsqueeze(0)
    m1_r, m1_c = int(layout["m1_rows"]), int(layout["m1_cols"])
    m2_r, m2_c = int(layout["m2_rows"]), int(layout["m2_cols"])
    kk = int(blobs.shape[0])
    if layout.get("colmajor", False):
        C = int(layout["C"])
        st1, st2 = int(layout["st1"]), int(layout["st2"])
        kw1, kw2 = int(layout["kw1"]), int(layout["kw2"])
        ks1, ks2 = int(layout["ks1"]), int(layout["ks2"])
        gu_p = (
            blobs[:, layout["gu_p_r0"] : layout["gu_p_r0"] + layout["gu_p_nr"], :]
            .reshape(kk, st1, kw1, C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        gu_s = (
            blobs[:, layout["gu_s_r0"] : layout["gu_s_r0"] + layout["gu_s_real"], :]
            .reshape(kk, st1, ks1, C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        dn_p = (
            blobs[:, layout["dn_p_r0"] : layout["dn_p_r0"] + layout["dn_p_nr"], :]
            .reshape(kk, st2, kw2, C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        dn_s = (
            blobs[:, layout["dn_s_r0"] : layout["dn_s_r0"] + layout["dn_s_real"], :]
            .reshape(kk, st2, ks2, C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        gu = dequant_int4_g64_torch(gu_p, gu_s, m1_r, m1_c)
        dn = dequant_int4_g64_torch(dn_p, dn_s, m2_r, m2_c)
        inv_sxd = None
        if layout.get("with_inv_sxd", False):
            sxd_flat = (
                blobs[:, layout["sxd_r0"] : layout["sxd_r0"] + layout["sxd_nr"], :]
                .contiguous().view(torch.float32).reshape(kk, -1)
            )
            inv_sxd = sxd_flat[:, :m2_c]
        if squeeze_0:
            return gu[0], dn[0], (inv_sxd[0] if inv_sxd is not None else None)
        return gu, dn, inv_sxd

    gu = dequant_int4_g64_torch(
        slice_blob_u8(blobs, layout["gu_p_off"], layout["gu_p_bytes"]),
        slice_blob_u8(blobs, layout["gu_s_off"], layout["gu_s_bytes"]),
        m1_r,
        m1_c,
    )
    dn = dequant_int4_g64_torch(
        slice_blob_u8(blobs, layout["dn_p_off"], layout["dn_p_bytes"]),
        slice_blob_u8(blobs, layout["dn_s_off"], layout["dn_s_bytes"]),
        m2_r,
        m2_c,
    )
    inv_sxd = None
    if layout.get("sxd_bytes", 0) > 0:
        inv_sxd = slice_blob_u8(blobs, layout["sxd_off"], layout["sxd_bytes"]).view(torch.float32).reshape(kk, m2_c)
    if squeeze_0:
        return gu[0], dn[0], (inv_sxd[0] if inv_sxd is not None else None)
    return gu, dn, inv_sxd


def eval_int4_g64_experts_decode(
    hbm_pool: torch.Tensor,
    slot_ids: list[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Batched K-expert INT4-g64 SwiGLU evaluation for T=1 decode (Pallas VMEM or static XLA)."""
    import torch.nn.functional as F
    from siphon.kernels import (
        eval_int4_g64_colmajor_decode_pallas,
        eval_int4_g64_experts_decode_fast,
        is_fast_mode,
    )

    if is_fast_mode() and hbm_pool.device.type == "tpu":
        if layout.get("colmajor", False):
            pal = eval_int4_g64_colmajor_decode_pallas(
                hbm_pool, slot_ids, x_b, top_w_f, layout, activation="silu", swiglu_limit=swiglu_limit
            )
            if pal is not None:
                return pal
        else:
            return eval_int4_g64_experts_decode_fast(
                hbm_pool, slot_ids, x_b, top_w_f, layout, swiglu_limit=swiglu_limit
            )

    if not isinstance(slot_ids, torch.Tensor):
        slot_ids = torch.tensor(slot_ids, dtype=torch.long, device=hbm_pool.device)
    I = int(layout["inter_size"])
    blobs = hbm_pool.index_select(0, slot_ids)
    gu, dn, inv_sxd = dequant_pair_int4_g64_blobs(blobs, layout)
    gu_out = bf16_einsum_f32("kid,d->ki", gu, x_b)  # [K, 2*I]
    g, u = gu_out[:, :I], gu_out[:, I:]
    if swiglu_limit > 0.0:
        g = torch.clamp(g, max=swiglu_limit)
        u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
    act_f = F.silu(g) * u
    if inv_sxd is not None:
        act_f = act_f * inv_sxd
    dn_out = bf16_einsum_f32("kdi,ki->kd", dn, act_f)  # [K, D]
    return (top_w_f.unsqueeze(-1) * dn_out).sum(dim=0)


def eval_int4_g64_moe_chunk(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: list[list[int]],
    top_w: torch.Tensor,
    layout: dict,
    chunk_k: int,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Fixed-chunk K-batched INT4-g64 SwiGLU MoE evaluator (Pallas VMEM or static XLA)."""
    import torch.nn.functional as F
    from siphon.kernels import (
        eval_int4_g64_colmajor_prefill_pallas,
        eval_int4_g64_moe_ragged,
        is_fast_mode,
    )

    T, D = x_moe.shape
    I = int(layout["inter_size"])
    x_b_all = x_moe.to(torch.float32)  # [T, D]
    top_w_f = top_w.to(torch.float32)  # [T, K]
    dev = x_moe.device

    if T == 1 and (chunk_k > 1 or (is_fast_mode() and dev.type == "tpu")):
        return eval_int4_g64_experts_decode(
            hbm_pool, slot_mat[0], x_b_all[0], top_w_f[0], layout, swiglu_limit=swiglu_limit
        ).unsqueeze(0)

    if is_fast_mode() and dev.type == "tpu":
        if layout.get("colmajor", False):
            pal_pf = eval_int4_g64_colmajor_prefill_pallas(
                hbm_pool, x_b_all, slot_mat, top_w_f, layout, activation="silu", swiglu_limit=swiglu_limit
            )
            if pal_pf is not None:
                return pal_pf
        else:
            res = eval_int4_g64_moe_ragged(
                hbm_pool, x_b_all, slot_mat, top_w_f, layout, swiglu_limit=swiglu_limit
            )
            if res is not None:
                return res

    by_slot: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(sid, []).append((t, k))

    top_w_np = top_w_f.cpu().numpy()
    unique_items = list(by_slot.items())
    out = torch.zeros((T, D), dtype=torch.float32, device=dev)
    for c0 in range(0, len(unique_items), chunk_k):
        chunk = unique_items[c0 : c0 + chunk_k]
        sids = [sid for sid, _ in chunk]
        w_np = np.zeros((chunk_k, T), dtype=np.float32)
        for idx_in_c, (_, pairs) in enumerate(chunk):
            for t_i, k_i in pairs:
                w_np[idx_in_c, t_i] += top_w_np[t_i, k_i]
        while len(sids) < chunk_k:
            sids.append(sids[0])
        idx_t = torch.tensor(sids, dtype=torch.long, device=dev)
        blobs = hbm_pool.index_select(0, idx_t)
        gu, dn, inv_sxd = dequant_pair_int4_g64_blobs(blobs, layout)
        gu_out = bf16_einsum_f32("kid,td->kti", gu, x_b_all)
        g, u = gu_out[..., :I], gu_out[..., I:]
        if swiglu_limit > 0.0:
            g = torch.clamp(g, max=swiglu_limit)
            u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
        act_f = F.silu(g) * u
        if inv_sxd is not None:
            act_f = act_f * inv_sxd.unsqueeze(1)
        ye = bf16_einsum_f32("kdi,kti->ktd", dn, act_f)
        w_t = torch.from_numpy(w_np).to(dev)
        out = out + (w_t.unsqueeze(-1) * ye).sum(dim=0)
        del blobs, gu, gu_out, g, u, act_f, dn, ye, w_t, idx_t
        sync_stride = max(1, 8 // chunk_k)
        if dev.type == "tpu" and len(unique_items) > chunk_k and (((c0 // chunk_k) + 1) % sync_stride == 0):
            torch.accelerator.synchronize()
    return out


def slot_shape_for_bytes(num_bytes: int) -> Tuple[int, int]:
    """Return TPU v5e tile-aligned (rows, 128) int32 shape holding >= num_bytes.

    On TPU v5e, native 32-bit tile geometry is (8, 128) = 4096 bytes.
    Keeping rows % 8 == 0 ensures zero layout padding so tpu-sync's
    major-dimension byte slicing maps 1:1 to HBM slots.
    """
    n_words = align_up(num_bytes, 4) // 4
    rows = align_up(math.ceil(n_words / 128), 8)
    return (rows, 128)


# ---------------------------------------------------------------------------
# INT8 per-row quantization (dense trunk weights)
# ---------------------------------------------------------------------------

def quantize_int8_rowwise_np(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out, in] float array to (int8 [out, in], float32 scale [out])."""
    w = np.asarray(w_f32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale.squeeze(-1))


def int8_linear(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Compute x @ (w_q * w_scale[:, None]).T (compiled BF16-MXU in fast mode, IEEE FP32 in parity mode)."""
    from siphon.kernels import int8_linear_fast, is_fast_mode

    if is_fast_mode() and x.device.type == "tpu":
        return int8_linear_fast(x, w_q, w_scale)

    x_f = x.to(torch.float32)
    out_dim = int(w_q.shape[0])
    if out_dim <= 32768:
        y = torch.matmul(x_f, w_q.to(torch.float32).transpose(-1, -2))
        return y * w_scale.to(torch.float32)
    parts = []
    for o0 in range(0, out_dim, 32768):
        o1 = min(out_dim, o0 + 32768)
        yc = torch.matmul(x_f, w_q[o0:o1].to(torch.float32).transpose(-1, -2))
        parts.append(yc * w_scale[o0:o1].to(torch.float32))
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# INT4-g64 symmetric quantization (generic packed expert blobs)
# ---------------------------------------------------------------------------

def quantize_int4_g64_np(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize 2D matrix [rows, cols] (cols % 64 == 0) to INT4-g64.

    Returns:
      packed_u8: [rows, cols // 2] uint8 (lo nibble = even col, hi nibble = odd col; biased by +8)
      scales_u16: [rows, cols // 64] uint16 (raw BF16 bit patterns)
    """
    w = np.asarray(w_f32, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 64 == 0, f"cols={cols} must be divisible by 64"
    g = cols // 64
    wg = w.reshape(rows, g, 64)
    amax = np.max(np.abs(wg), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wg / scale), -8, 7).astype(np.int8).reshape(rows, cols)
    u = (q.astype(np.int16) + 8).astype(np.uint8)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    s_u32 = scale.squeeze(-1).view(np.uint32)
    s_u16 = (
        (s_u32 + np.uint32(0x7FFF) + ((s_u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    ).astype(np.uint16)
    return np.ascontiguousarray(packed), np.ascontiguousarray(s_u16)


def can_use_colmajor_pair(m1_rows: int, m1_cols: int, m2_rows: int, m2_cols: int) -> bool:
    """Return True if a 2-matrix expert/slab can use zero-padding TPU (8, 128) col-major Pallas layout."""
    c = math.gcd(m1_rows, m2_rows)
    return (c >= 128) and (c % 128 == 0) and (m1_cols % 128 == 0) and (m2_cols % 128 == 0)


def qwen4_expert_layout(hidden_size: int, inter_size: int, *, colmajor: bool = False) -> dict:
    """Compute exact byte/row offsets for one INT4-g64 (gate_up [2*I, D], down [D, I]) expert blob."""
    return pair_int4_g64_layout(2 * inter_size, hidden_size, hidden_size, inter_size, colmajor=colmajor)


def pair_int4_g64_layout(
    m1_rows: int,
    m1_cols: int,
    m2_rows: int,
    m2_cols: int,
    with_inv_sxd: bool = False,
    *,
    colmajor: bool = False,
) -> dict:
    """Generic INT4-g64 2-matrix expert layout (512-byte row-major OR zero-padding TPU col-major)."""
    if colmajor:
        C = math.gcd(m1_rows, m2_rows)
        assert C % 128 == 0 and m1_cols % 128 == 0 and m2_cols % 128 == 0, (
            f"colmajor INT4-g64 requires gcd(m1_rows, m2_rows)%128==0 and cols%128==0; "
            f"got ({m1_rows}, {m1_cols}) / ({m2_rows}, {m2_cols})"
        )
        while C > 2048 and (C // 2) % 128 == 0:
            C //= 2
        st1 = m1_rows // C
        st2 = m2_rows // C
        kw1, kw2 = m1_cols // 8, m2_cols // 8
        ks1, ks2 = m1_cols // 128, m2_cols // 128

        def _pick_tw(kw: int) -> int:
            for cand in (256, 128, 64, 32, 16):
                if kw % cand == 0 and cand * C * 4 <= 2 * 1024 * 1024:
                    return cand
            for cand in (112, 96, 80, 48, 32, 16):
                if kw % cand == 0 and cand * C * 4 <= 2 * 1024 * 1024:
                    return cand
            return 16

        tw1, tw2 = _pick_tw(kw1), _pick_tw(kw2)
        r = 0
        gu_p_r0 = r; gu_p_nr = st1 * kw1; r += align_up(gu_p_nr, 8)
        gu_s_r0 = r; gu_s_real = st1 * ks1; gu_s_nr = align_up(gu_s_real, 8); r += gu_s_nr
        dn_p_r0 = r; dn_p_nr = st2 * kw2; r += align_up(dn_p_nr, 8)
        dn_s_r0 = r; dn_s_real = st2 * ks2; dn_s_nr = align_up(dn_s_real, 8); r += dn_s_nr
        sxd_r0 = r; sxd_nr = 0
        if with_inv_sxd:
            sxd_nr = align_up(math.ceil(m2_cols / C), 8)
            r += sxd_nr
        tot_r = align_up(r, 8)
        return {
            "colmajor": True,
            "C": C, "st1": st1, "st2": st2,
            "kw1": kw1, "kw2": kw2, "ks1": ks1, "ks2": ks2, "tw1": tw1, "tw2": tw2,
            "gu_p_r0": gu_p_r0, "gu_p_nr": gu_p_nr,
            "gu_s_r0": gu_s_r0, "gu_s_real": gu_s_real, "gu_s_nr": gu_s_nr,
            "dn_p_r0": dn_p_r0, "dn_p_nr": dn_p_nr,
            "dn_s_r0": dn_s_r0, "dn_s_real": dn_s_real, "dn_s_nr": dn_s_nr,
            "sxd_r0": sxd_r0, "sxd_nr": sxd_nr, "with_inv_sxd": with_inv_sxd,
            "sxd_bytes": (m2_cols * 4) if with_inv_sxd else 0,
            "total_bytes": tot_r * C * 4,
            "slot_shape": (tot_r, C),
            "m1_rows": m1_rows, "m1_cols": m1_cols,
            "m2_rows": m2_rows, "m2_cols": m2_cols,
            "hidden_size": m1_cols, "inter_size": m2_cols,
        }

    gu_p_bytes = m1_rows * (m1_cols // 2)
    gu_s_bytes = m1_rows * (m1_cols // 64) * 2
    dn_p_bytes = m2_rows * (m2_cols // 2)
    dn_s_bytes = m2_rows * (m2_cols // 64) * 2
    sxd_bytes = (m2_cols * 4) if with_inv_sxd else 0
    off = 0
    gu_p_off = off; off = align_up(off + gu_p_bytes, 512)
    gu_s_off = off; off = align_up(off + gu_s_bytes, 512)
    dn_p_off = off; off = align_up(off + dn_p_bytes, 512)
    dn_s_off = off; off = align_up(off + dn_s_bytes, 512)
    sxd_off = off
    if sxd_bytes > 0:
        off = align_up(off + sxd_bytes, 512)
    rows, cols = slot_shape_for_bytes(off)
    return {
        "colmajor": False,
        "gu_p_off": gu_p_off,
        "gu_p_bytes": gu_p_bytes,
        "gu_s_off": gu_s_off,
        "gu_s_bytes": gu_s_bytes,
        "dn_p_off": dn_p_off,
        "dn_p_bytes": dn_p_bytes,
        "dn_s_off": dn_s_off,
        "dn_s_bytes": dn_s_bytes,
        "sxd_off": sxd_off,
        "sxd_bytes": sxd_bytes,
        "with_inv_sxd": with_inv_sxd,
        "total_bytes": off,
        "slot_shape": (rows, cols),
        "m1_rows": m1_rows,
        "m1_cols": m1_cols,
        "m2_rows": m2_rows,
        "m2_cols": m2_cols,
        "hidden_size": m1_cols,
        "inter_size": m2_cols,
    }


def pack_pair_int4_g64_prequant(
    gu_p: np.ndarray,
    gu_s: np.ndarray,
    dn_p: np.ndarray,
    dn_s: np.ndarray,
    layout: dict,
    inv_sxd: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pack pre-quantized INT4-g64 `(gu_p, gu_s, dn_p, dn_s)` into int32 `[slot_rows, slot_cols]`."""
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        C, st1, st2 = layout["C"], layout["st1"], layout["st2"]
        buf = np.zeros((slot_rows, slot_cols), dtype=np.int32)
        buf[layout["gu_p_r0"] : layout["gu_p_r0"] + layout["gu_p_nr"], :] = (
            np.ascontiguousarray(gu_p).view(np.int32).reshape(st1, C, layout["kw1"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["gu_s_r0"] : layout["gu_s_r0"] + layout["gu_s_real"], :] = (
            np.ascontiguousarray(gu_s).view(np.int32).reshape(st1, C, layout["ks1"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["dn_p_r0"] : layout["dn_p_r0"] + layout["dn_p_nr"], :] = (
            np.ascontiguousarray(dn_p).view(np.int32).reshape(st2, C, layout["kw2"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["dn_s_r0"] : layout["dn_s_r0"] + layout["dn_s_real"], :] = (
            np.ascontiguousarray(dn_s).view(np.int32).reshape(st2, C, layout["ks2"]).transpose(0, 2, 1).reshape(-1, C)
        )
        if inv_sxd is not None and layout.get("with_inv_sxd", False):
            flat = np.zeros(layout["sxd_nr"] * C, dtype=np.float32)
            flat[: layout["m2_cols"]] = np.asarray(inv_sxd, dtype=np.float32).reshape(-1)
            buf[layout["sxd_r0"] : layout["sxd_r0"] + layout["sxd_nr"], :] = flat.view(np.int32).reshape(layout["sxd_nr"], C)
        return buf

    buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
    buf[layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = np.ascontiguousarray(gu_p).view(np.uint8).reshape(-1)
    buf[layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = np.ascontiguousarray(gu_s).view(np.uint8).reshape(-1)
    buf[layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = np.ascontiguousarray(dn_p).view(np.uint8).reshape(-1)
    buf[layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = np.ascontiguousarray(dn_s).view(np.uint8).reshape(-1)
    if inv_sxd is not None and layout.get("sxd_bytes", 0) > 0:
        buf[layout["sxd_off"] : layout["sxd_off"] + layout["sxd_bytes"]] = np.ascontiguousarray(inv_sxd, dtype=np.float32).view(np.uint8).reshape(-1)
    return buf.view(np.int32).reshape(slot_rows, slot_cols)


def pack_qwen4_expert_int4_g64(
    gate_up_f32: np.ndarray,
    down_f32: np.ndarray,
    layout: dict,
    inv_sxd: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pack one INT4-g64 expert (gate_up, down) into int32 [slot_rows, slot_cols]."""
    gu_p, gu_s = quantize_int4_g64_np(gate_up_f32)
    dn_p, dn_s = quantize_int4_g64_np(down_f32)
    return pack_pair_int4_g64_prequant(gu_p, gu_s, dn_p, dn_s, layout, inv_sxd=inv_sxd)


def pack_qwen4_layer_int4_g64_batch(
    gate_up_all: np.ndarray,
    down_all: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Vectorized pack of [E, m1_rows, m1_cols] + [E, m2_rows, m2_cols] -> int32 [E, slot_rows, slot_cols]."""
    E = gate_up_all.shape[0]
    slot_rows, slot_cols = layout["slot_shape"]
    slot_bytes = slot_rows * slot_cols * 4

    def _quant_batch(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = np.asarray(w, dtype=np.float32)
        b, r, c = w.shape
        g = c // 64
        wg = w.reshape(b, r, g, 64)
        amax = np.max(np.abs(wg), axis=-1, keepdims=True)
        scale = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(wg / scale), -8, 7).astype(np.int8).reshape(b, r, c)
        u = (q.astype(np.int16) + 8).astype(np.uint8)
        packed = (u[:, :, 0::2] & 0x0F) | ((u[:, :, 1::2] & 0x0F) << 4)
        s_u32 = scale.squeeze(-1).view(np.uint32)
        s_u16 = (
            (s_u32 + np.uint32(0x7FFF) + ((s_u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        ).astype(np.uint16)
        return np.ascontiguousarray(packed), np.ascontiguousarray(s_u16)

    gu_p, gu_s = _quant_batch(gate_up_all)
    dn_p, dn_s = _quant_batch(down_all)

    if layout.get("colmajor", False):
        C, st1, st2 = layout["C"], layout["st1"], layout["st2"]
        buf = np.zeros((E, slot_rows, slot_cols), dtype=np.int32)
        buf[:, layout["gu_p_r0"] : layout["gu_p_r0"] + layout["gu_p_nr"], :] = (
            gu_p.view(np.int32).reshape(E, st1, C, layout["kw1"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
        )
        buf[:, layout["gu_s_r0"] : layout["gu_s_r0"] + layout["gu_s_real"], :] = (
            gu_s.view(np.int32).reshape(E, st1, C, layout["ks1"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
        )
        buf[:, layout["dn_p_r0"] : layout["dn_p_r0"] + layout["dn_p_nr"], :] = (
            dn_p.view(np.int32).reshape(E, st2, C, layout["kw2"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
        )
        buf[:, layout["dn_s_r0"] : layout["dn_s_r0"] + layout["dn_s_real"], :] = (
            dn_s.view(np.int32).reshape(E, st2, C, layout["ks2"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
        )
        return buf

    buf = np.zeros((E, slot_bytes), dtype=np.uint8)
    buf[:, layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = gu_p.reshape(E, -1)
    buf[:, layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = gu_s.view(np.uint8).reshape(E, -1)
    buf[:, layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dn_p.reshape(E, -1)
    buf[:, layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = dn_s.view(np.uint8).reshape(E, -1)
    return buf.view(np.int32).reshape(E, slot_rows, slot_cols)


def dequant_int4_g64_torch(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Dequantize [..., rows*cols//2] uint8 + [..., rows*(cols//64)*2] uint8 (BF16 scales) -> bf16 [..., rows, cols]."""
    batch_shape = packed_u8.shape[:-1]
    p = packed_u8.reshape(*batch_shape, rows, cols // 2)
    lo = (p & 0x0F).to(torch.int8) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
    w_i8 = torch.stack([lo, hi], dim=-1).reshape(*batch_shape, rows, cols // 64, 64)
    s_bf16 = scales_u8.contiguous().view(torch.bfloat16).reshape(*batch_shape, rows, cols // 64, 1)
    return (w_i8.to(torch.bfloat16) * s_bf16).reshape(*batch_shape, rows, cols)


# ---------------------------------------------------------------------------
# Branchless TorchTPU VPU bit-decoders (E2M1, FP8 E4M3FN, UE8M0)
# ---------------------------------------------------------------------------

def _e2m1_nibbles_to_bf16(nibbles_u8: torch.Tensor) -> torch.Tensor:
    """Branchless bit-exact FP4 E2M1 decode -> bfloat16 (zero LUT gathers on TPU VPU)."""
    n = nibbles_u8.to(torch.int32)
    sign_bits = (n & 8) << 28
    mag = n & 7
    norm_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
    mag_bits = torch.where(mag < 2, mag * 0x3F000000, norm_bits)
    return (sign_bits | mag_bits).view(torch.float32).to(torch.bfloat16)


def _e4m3_u8_to_bf16(u8: torch.Tensor) -> torch.Tensor:
    """Native FP8 E4M3FN bitcast -> bfloat16 (zero LUT gathers on TPU VPU)."""
    vals = u8.contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16)
    return torch.where((u8 & 0x7F) == 0x7F, torch.zeros_like(vals), vals)


def _ue8m0_u8_to_bf16(u8: torch.Tensor) -> torch.Tensor:
    """Bit-exact UE8M0 power-of-two decode -> bfloat16 (zero LUT gathers on TPU VPU)."""
    e = u8.to(torch.int32)
    valid = (e > 0) & (e < 255)
    bits = torch.where(valid, e << 23, torch.zeros_like(e))
    return bits.view(torch.float32).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# NVFP4 (E2M1 nibbles + E4M3FN group-16 scales + outer scale) for Inkling-2-Mini
# ---------------------------------------------------------------------------

def inkling2_expert_layout(hidden_size: int, inter_size: int, *, colmajor: bool = False) -> dict:
    """Compute exact byte/row offsets for one native NVFP4 Inkling-2-Mini expert blob.

    When `colmajor=True` (requires `2 * inter_size == hidden_size`, `hidden_size % 256 == 0`,
    `inter_size % 128 == 0`), packs weights in TPU-v5e `(8, 128)` col-major `[cols // 8, D]`
    order with slot_shape `(tot_r, D)` so Mosaic TPU Pallas VMEM-fused kernels can read
    directly from `hbm_pool` with zero reshape or gather copy (~50x faster than `index_select`).
    """
    if colmajor:
        D = hidden_size
        I = inter_size
        assert 2 * I == D and D % 256 == 0 and I % 128 == 0, (
            f"colmajor NVFP4 requires 2*I==D, D%256==0, I%128==0; got D={D}, I={I}"
        )
        r = 0
        hdr_r0 = r; hdr_nr = 8; r += hdr_nr
        w13_p_r0 = r; w13_p_nr = D // 8; r += w13_p_nr
        w13_s_r0 = r; w13_s_real = D // 64; w13_s_nr = align_up(w13_s_real, 8); r += w13_s_nr
        w2_p_r0 = r; w2_p_nr = I // 8; r += w2_p_nr
        w2_s_r0 = r; w2_s_real = I // 64; w2_s_nr = align_up(w2_s_real, 8); r += w2_s_nr
        tot_r = align_up(r, 8)
        return {
            "colmajor": True,
            "hdr_r0": hdr_r0,
            "hdr_nr": hdr_nr,
            "w13_p_r0": w13_p_r0,
            "w13_p_nr": w13_p_nr,
            "w13_s_r0": w13_s_r0,
            "w13_s_real": w13_s_real,
            "w13_s_nr": w13_s_nr,
            "w2_p_r0": w2_p_r0,
            "w2_p_nr": w2_p_nr,
            "w2_s_r0": w2_s_r0,
            "w2_s_real": w2_s_real,
            "w2_s_nr": w2_s_nr,
            "total_bytes": tot_r * D * 4,
            "slot_shape": (tot_r, D),
            "hidden_size": D,
            "inter_size": I,
        }

    hdr_bytes = 512
    w13_p_bytes = (2 * inter_size) * (hidden_size // 2)
    w13_s_bytes = (2 * inter_size) * (hidden_size // 16)
    w2_p_bytes = hidden_size * (inter_size // 2)
    w2_s_bytes = hidden_size * (inter_size // 16)
    off = hdr_bytes
    w13_p_off = off; off = align_up(off + w13_p_bytes, 512)
    w13_s_off = off; off = align_up(off + w13_s_bytes, 512)
    w2_p_off = off; off = align_up(off + w2_p_bytes, 512)
    w2_s_off = off; off = align_up(off + w2_s_bytes, 512)
    rows, cols = slot_shape_for_bytes(off)
    return {
        "colmajor": False,
        "hdr_bytes": hdr_bytes,
        "w13_p_off": w13_p_off,
        "w13_p_bytes": w13_p_bytes,
        "w13_s_off": w13_s_off,
        "w13_s_bytes": w13_s_bytes,
        "w2_p_off": w2_p_off,
        "w2_p_bytes": w2_p_bytes,
        "w2_s_off": w2_s_off,
        "w2_s_bytes": w2_s_bytes,
        "total_bytes": off,
        "slot_shape": (rows, cols),
        "hidden_size": hidden_size,
        "inter_size": inter_size,
    }


def pack_inkling2_expert_nvfp4(
    w13_packed_u8: np.ndarray,
    w13_scale_u8: np.ndarray,
    w13_outer: float,
    w2_packed_u8: np.ndarray,
    w2_scale_u8: np.ndarray,
    w2_outer: float,
    layout: dict,
) -> np.ndarray:
    """Pack one native HF NVFP4 Inkling-2-Mini expert into int32 [slot_rows, slot_cols]."""
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        D = layout["hidden_size"]
        I = layout["inter_size"]
        buf = np.zeros((slot_rows, slot_cols), dtype=np.int32)
        buf[0, :] = np.float32(w13_outer).view(np.int32)
        buf[1, :] = np.float32(w2_outer).view(np.int32)
        buf[layout["w13_p_r0"] : layout["w13_p_r0"] + layout["w13_p_nr"], :] = (
            np.ascontiguousarray(w13_packed_u8).view(np.int32).reshape(2 * I, D // 8).T
        )
        buf[layout["w13_s_r0"] : layout["w13_s_r0"] + layout["w13_s_real"], :] = (
            np.ascontiguousarray(w13_scale_u8).view(np.int32).reshape(2 * I, D // 64).T
        )
        buf[layout["w2_p_r0"] : layout["w2_p_r0"] + layout["w2_p_nr"], :] = (
            np.ascontiguousarray(w2_packed_u8).view(np.int32).reshape(D, I // 8).T
        )
        buf[layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :] = (
            np.ascontiguousarray(w2_scale_u8).view(np.int32).reshape(D, I // 64).T
        )
        return buf

    buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
    hdr = np.array([w13_outer, w2_outer, 0.0, 0.0], dtype=np.float32)
    buf[0:16] = hdr.view(np.uint8)
    for key_off, arr in (
        ("w13_p_off", w13_packed_u8),
        ("w13_s_off", w13_scale_u8),
        ("w2_p_off", w2_packed_u8),
        ("w2_s_off", w2_scale_u8),
    ):
        flat = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        off = layout[key_off]
        buf[off : off + flat.size] = flat
    return buf.view(np.int32).reshape(slot_rows, slot_cols)


def pack_inkling2_layer_nvfp4_batch(
    w13_packed_u8: np.ndarray,
    w13_scale_u8: np.ndarray,
    w13_outer_arr: np.ndarray,
    w2_packed_u8: np.ndarray,
    w2_scale_u8: np.ndarray,
    w2_outer_arr: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Vectorized pack of [E, ...] NVFP4 Inkling-2-Mini experts into int32 [E, slot_rows, slot_cols]."""
    E = int(w13_packed_u8.shape[0])
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        D = layout["hidden_size"]
        I = layout["inter_size"]
        buf = np.zeros((E, slot_rows, slot_cols), dtype=np.int32)
        buf[:, 0, :] = np.asarray(w13_outer_arr, dtype=np.float32).view(np.int32)[:, None]
        buf[:, 1, :] = np.asarray(w2_outer_arr, dtype=np.float32).view(np.int32)[:, None]
        buf[:, layout["w13_p_r0"] : layout["w13_p_r0"] + layout["w13_p_nr"], :] = np.transpose(
            np.ascontiguousarray(w13_packed_u8).view(np.int32).reshape(E, 2 * I, D // 8), (0, 2, 1)
        )
        buf[:, layout["w13_s_r0"] : layout["w13_s_r0"] + layout["w13_s_real"], :] = np.transpose(
            np.ascontiguousarray(w13_scale_u8).view(np.int32).reshape(E, 2 * I, D // 64), (0, 2, 1)
        )
        buf[:, layout["w2_p_r0"] : layout["w2_p_r0"] + layout["w2_p_nr"], :] = np.transpose(
            np.ascontiguousarray(w2_packed_u8).view(np.int32).reshape(E, D, I // 8), (0, 2, 1)
        )
        buf[:, layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :] = np.transpose(
            np.ascontiguousarray(w2_scale_u8).view(np.int32).reshape(E, D, I // 64), (0, 2, 1)
        )
        return buf
    out = np.empty((E, slot_rows, slot_cols), dtype=np.int32)
    for e in range(E):
        out[e] = pack_inkling2_expert_nvfp4(
            w13_packed_u8[e], w13_scale_u8[e], float(w13_outer_arr[e]),
            w2_packed_u8[e], w2_scale_u8[e], float(w2_outer_arr[e]), layout,
        )
    return out


def dequant_nvfp4_torch(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    outer_scale: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Dequantize NVFP4 tensor on TorchTPU to bfloat16 [..., rows, cols]."""
    batch_shape = packed_u8.shape[:-1]
    p = packed_u8.reshape(*batch_shape, rows, cols // 2)
    lo = _e2m1_nibbles_to_bf16(p & 0x0F)
    hi = _e2m1_nibbles_to_bf16((p >> 4) & 0x0F)
    w = torch.stack([lo, hi], dim=-1).reshape(*batch_shape, rows, cols // 16, 16)
    sc_blk = _e4m3_u8_to_bf16(scales_u8).reshape(*batch_shape, rows, cols // 16, 1)
    outer = outer_scale.to(torch.bfloat16).reshape(*batch_shape, 1, 1, 1)
    return (w * (sc_blk * outer)).reshape(*batch_shape, rows, cols)


# ---------------------------------------------------------------------------
# MXFP8 (FP8 E4M3FN weights + UE8M0 group-32 scales) for Inkling-2-Mini L20..23
# ---------------------------------------------------------------------------

def inkling2_mxfp8_expert_layout(hidden_size: int, inter_size: int, *, colmajor: bool = False) -> dict:
    """Compute exact byte/row offsets for one native MXFP8 Inkling-2-Mini expert blob."""
    if colmajor:
        D = hidden_size
        I = inter_size
        assert 2 * I == D and D % 256 == 0 and I % 128 == 0, (
            f"colmajor MXFP8 requires 2*I==D, D%256==0, I%128==0; got D={D}, I={I}"
        )
        r = 0
        w13_w_r0 = r; w13_w_nr = D // 4; r += w13_w_nr
        w13_s_r0 = r; w13_s_real = D // 128; w13_s_nr = align_up(w13_s_real, 8); r += w13_s_nr
        w2_w_r0 = r; w2_w_nr = I // 4; r += w2_w_nr
        w2_s_r0 = r; w2_s_real = I // 128; w2_s_nr = align_up(w2_s_real, 8); r += w2_s_nr
        tot_r = align_up(r, 8)
        return {
            "colmajor": True,
            "w13_w_r0": w13_w_r0,
            "w13_w_nr": w13_w_nr,
            "w13_s_r0": w13_s_r0,
            "w13_s_real": w13_s_real,
            "w13_s_nr": w13_s_nr,
            "w2_w_r0": w2_w_r0,
            "w2_w_nr": w2_w_nr,
            "w2_s_r0": w2_s_r0,
            "w2_s_real": w2_s_real,
            "w2_s_nr": w2_s_nr,
            "total_bytes": tot_r * D * 4,
            "slot_shape": (tot_r, D),
            "hidden_size": D,
            "inter_size": I,
        }

    w13_w_bytes = (2 * inter_size) * hidden_size
    w13_s_bytes = (2 * inter_size) * (hidden_size // 32)
    w2_w_bytes = hidden_size * inter_size
    w2_s_bytes = hidden_size * (inter_size // 32)
    off = 0
    w13_w_off = off; off = align_up(off + w13_w_bytes, 512)
    w13_s_off = off; off = align_up(off + w13_s_bytes, 512)
    w2_w_off = off; off = align_up(off + w2_w_bytes, 512)
    w2_s_off = off; off = align_up(off + w2_s_bytes, 512)
    rows, cols = slot_shape_for_bytes(off)
    return {
        "colmajor": False,
        "w13_w_off": w13_w_off,
        "w13_w_bytes": w13_w_bytes,
        "w13_s_off": w13_s_off,
        "w13_s_bytes": w13_s_bytes,
        "w2_w_off": w2_w_off,
        "w2_w_bytes": w2_w_bytes,
        "w2_s_off": w2_s_off,
        "w2_s_bytes": w2_s_bytes,
        "total_bytes": off,
        "slot_shape": (rows, cols),
        "hidden_size": hidden_size,
        "inter_size": inter_size,
    }


def pack_inkling2_expert_mxfp8(
    w13_w_u8: np.ndarray,
    w13_s_u8: np.ndarray,
    w2_w_u8: np.ndarray,
    w2_s_u8: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Pack one native HF MXFP8 Inkling-2-Mini expert into int32 [slot_rows, slot_cols]."""
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        D = layout["hidden_size"]
        I = layout["inter_size"]
        buf = np.zeros((slot_rows, slot_cols), dtype=np.int32)
        buf[layout["w13_w_r0"] : layout["w13_w_r0"] + layout["w13_w_nr"], :] = (
            np.ascontiguousarray(w13_w_u8).view(np.int32).reshape(2 * I, D // 4).T
        )
        buf[layout["w13_s_r0"] : layout["w13_s_r0"] + layout["w13_s_real"], :] = (
            np.ascontiguousarray(w13_s_u8).view(np.int32).reshape(2 * I, D // 128).T
        )
        buf[layout["w2_w_r0"] : layout["w2_w_r0"] + layout["w2_w_nr"], :] = (
            np.ascontiguousarray(w2_w_u8).view(np.int32).reshape(D, I // 4).T
        )
        buf[layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :] = (
            np.ascontiguousarray(w2_s_u8).view(np.int32).reshape(D, I // 128).T
        )
        return buf

    buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
    for key_off, arr in (
        ("w13_w_off", w13_w_u8),
        ("w13_s_off", w13_s_u8),
        ("w2_w_off", w2_w_u8),
        ("w2_s_off", w2_s_u8),
    ):
        flat = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        off = layout[key_off]
        buf[off : off + flat.size] = flat
    return buf.view(np.int32).reshape(slot_rows, slot_cols)


def pack_inkling2_layer_mxfp8_batch(
    w13_w_u8: np.ndarray,
    w13_s_u8: np.ndarray,
    w2_w_u8: np.ndarray,
    w2_s_u8: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Vectorized pack of [E, ...] MXFP8 Inkling-2-Mini experts into int32 [E, slot_rows, slot_cols]."""
    E = int(w13_w_u8.shape[0])
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        D = layout["hidden_size"]
        I = layout["inter_size"]
        buf = np.zeros((E, slot_rows, slot_cols), dtype=np.int32)
        buf[:, layout["w13_w_r0"] : layout["w13_w_r0"] + layout["w13_w_nr"], :] = np.transpose(
            np.ascontiguousarray(w13_w_u8).view(np.int32).reshape(E, 2 * I, D // 4), (0, 2, 1)
        )
        buf[:, layout["w13_s_r0"] : layout["w13_s_r0"] + layout["w13_s_real"], :] = np.transpose(
            np.ascontiguousarray(w13_s_u8).view(np.int32).reshape(E, 2 * I, D // 128), (0, 2, 1)
        )
        buf[:, layout["w2_w_r0"] : layout["w2_w_r0"] + layout["w2_w_nr"], :] = np.transpose(
            np.ascontiguousarray(w2_w_u8).view(np.int32).reshape(E, D, I // 4), (0, 2, 1)
        )
        buf[:, layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :] = np.transpose(
            np.ascontiguousarray(w2_s_u8).view(np.int32).reshape(E, D, I // 128), (0, 2, 1)
        )
        return buf
    out = np.empty((E, slot_rows, slot_cols), dtype=np.int32)
    for e in range(E):
        out[e] = pack_inkling2_expert_mxfp8(w13_w_u8[e], w13_s_u8[e], w2_w_u8[e], w2_s_u8[e], layout)
    return out


def dequant_mxfp8_torch(
    weights_u8: torch.Tensor,
    scales_ue8m0_u8: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Dequantize MXFP8 tensor on TorchTPU to bfloat16 [..., rows, cols]."""
    batch_shape = weights_u8.shape[:-1]
    w = _e4m3_u8_to_bf16(weights_u8).reshape(*batch_shape, rows, cols // 32, 32)
    sc = _ue8m0_u8_to_bf16(scales_ue8m0_u8).reshape(*batch_shape, rows, cols // 32, 1)
    return (w * sc).reshape(*batch_shape, rows, cols)


# ---------------------------------------------------------------------------
# MXFP4 (FP4 E2M1 nibbles + UE8M0 group-32 scales) for NemoChonk / Qwen3.6
# ---------------------------------------------------------------------------

def pair_mxfp4_layout(
    m1_rows: int, m1_cols: int, m2_rows: int, m2_cols: int, *, colmajor: bool = False
) -> dict:
    """Compute exact offsets for one native MXFP4 2-matrix expert blob (row-major or TPU col-major)."""
    if colmajor:
        C = math.gcd(m1_rows, m2_rows)
        assert C % 128 == 0 and m1_cols % 128 == 0 and m2_cols % 128 == 0, (
            f"colmajor MXFP4 requires gcd(m1_rows, m2_rows)%128==0 and cols%128==0; "
            f"got ({m1_rows}, {m1_cols}) / ({m2_rows}, {m2_cols})"
        )
        while C > 2048 and (C // 2) % 128 == 0:
            C //= 2
        st1, st2 = m1_rows // C, m2_rows // C
        kw1, kw2 = m1_cols // 8, m2_cols // 8
        ks1, ks2 = m1_cols // 128, m2_cols // 128

        def _pick_tw(kw: int) -> int:
            for cand in (256, 128, 96, 64, 48, 32, 16):
                if kw % cand == 0 and cand * C * 4 <= 2 * 1024 * 1024:
                    return cand
            return 16

        tw1, tw2 = _pick_tw(kw1), _pick_tw(kw2)
        r = 0
        w1_p_r0 = r; w1_p_nr = st1 * kw1; r += align_up(w1_p_nr, 8)
        w1_s_r0 = r; w1_s_real = st1 * ks1; w1_s_nr = align_up(w1_s_real, 8); r += w1_s_nr
        w2_p_r0 = r; w2_p_nr = st2 * kw2; r += align_up(w2_p_nr, 8)
        w2_s_r0 = r; w2_s_real = st2 * ks2; w2_s_nr = align_up(w2_s_real, 8); r += w2_s_nr
        tot_r = align_up(r, 8)
        return {
            "colmajor": True, "C": C, "st1": st1, "st2": st2,
            "kw1": kw1, "kw2": kw2, "ks1": ks1, "ks2": ks2, "tw1": tw1, "tw2": tw2,
            "w1_p_r0": w1_p_r0, "w1_p_nr": w1_p_nr, "w1_s_r0": w1_s_r0, "w1_s_real": w1_s_real, "w1_s_nr": w1_s_nr,
            "w2_p_r0": w2_p_r0, "w2_p_nr": w2_p_nr, "w2_s_r0": w2_s_r0, "w2_s_real": w2_s_real, "w2_s_nr": w2_s_nr,
            "total_bytes": tot_r * C * 4,
            "slot_shape": (tot_r, C),
            "m1_rows": m1_rows, "m1_cols": m1_cols, "m2_rows": m2_rows, "m2_cols": m2_cols,
        }

    w1_p_bytes = m1_rows * (m1_cols // 2)
    w1_s_bytes = m1_rows * (m1_cols // 32)
    w2_p_bytes = m2_rows * (m2_cols // 2)
    w2_s_bytes = m2_rows * (m2_cols // 32)
    off = 0
    w1_p_off = off; off = align_up(off + w1_p_bytes, 512)
    w1_s_off = off; off = align_up(off + w1_s_bytes, 512)
    w2_p_off = off; off = align_up(off + w2_p_bytes, 512)
    w2_s_off = off; off = align_up(off + w2_s_bytes, 512)
    rows, cols = slot_shape_for_bytes(off)
    return {
        "colmajor": False,
        "w1_p_off": w1_p_off,
        "w1_p_bytes": w1_p_bytes,
        "w1_s_off": w1_s_off,
        "w1_s_bytes": w1_s_bytes,
        "w2_p_off": w2_p_off,
        "w2_p_bytes": w2_p_bytes,
        "w2_s_off": w2_s_off,
        "w2_s_bytes": w2_s_bytes,
        "total_bytes": off,
        "slot_shape": (rows, cols),
        "m1_rows": m1_rows,
        "m1_cols": m1_cols,
        "m2_rows": m2_rows,
        "m2_cols": m2_cols,
    }


def pack_pair_mxfp4(
    w1_p_u8: np.ndarray,
    w1_s_u8: np.ndarray,
    w2_p_u8: np.ndarray,
    w2_s_u8: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Pack one native MXFP4 2-matrix expert into int32 [slot_rows, slot_cols]."""
    slot_rows, slot_cols = layout["slot_shape"]
    if layout.get("colmajor", False):
        C, st1, st2 = layout["C"], layout["st1"], layout["st2"]
        buf = np.zeros((slot_rows, slot_cols), dtype=np.int32)
        buf[layout["w1_p_r0"] : layout["w1_p_r0"] + layout["w1_p_nr"], :] = (
            np.ascontiguousarray(w1_p_u8).view(np.int32).reshape(st1, C, layout["kw1"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["w1_s_r0"] : layout["w1_s_r0"] + layout["w1_s_real"], :] = (
            np.ascontiguousarray(w1_s_u8).view(np.int32).reshape(st1, C, layout["ks1"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["w2_p_r0"] : layout["w2_p_r0"] + layout["w2_p_nr"], :] = (
            np.ascontiguousarray(w2_p_u8).view(np.int32).reshape(st2, C, layout["kw2"]).transpose(0, 2, 1).reshape(-1, C)
        )
        buf[layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :] = (
            np.ascontiguousarray(w2_s_u8).view(np.int32).reshape(st2, C, layout["ks2"]).transpose(0, 2, 1).reshape(-1, C)
        )
        return buf

    buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
    for key_off, arr in (
        ("w1_p_off", w1_p_u8),
        ("w1_s_off", w1_s_u8),
        ("w2_p_off", w2_p_u8),
        ("w2_s_off", w2_s_u8),
    ):
        flat = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        off = layout[key_off]
        buf[off : off + flat.size] = flat
    return buf.view(np.int32).reshape(slot_rows, slot_cols)


def dequant_pair_mxfp4_blobs(blobs: torch.Tensor, layout: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack `[..., slot_rows, slot_cols]` OCP MXFP4 blobs (row-major or col-major) -> `(w1, w2)`."""
    squeeze_0 = blobs.ndim == 2
    if squeeze_0:
        blobs = blobs.unsqueeze(0)
    m1_r, m1_c = int(layout["m1_rows"]), int(layout["m1_cols"])
    m2_r, m2_c = int(layout["m2_rows"]), int(layout["m2_cols"])
    kk = int(blobs.shape[0])
    if layout.get("colmajor", False):
        C = int(layout["C"])
        st1, st2 = int(layout["st1"]), int(layout["st2"])
        w1_p = (
            blobs[:, layout["w1_p_r0"] : layout["w1_p_r0"] + layout["w1_p_nr"], :]
            .reshape(kk, st1, int(layout["kw1"]), C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        w1_s = (
            blobs[:, layout["w1_s_r0"] : layout["w1_s_r0"] + layout["w1_s_real"], :]
            .reshape(kk, st1, int(layout["ks1"]), C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        w2_p = (
            blobs[:, layout["w2_p_r0"] : layout["w2_p_r0"] + layout["w2_p_nr"], :]
            .reshape(kk, st2, int(layout["kw2"]), C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        w2_s = (
            blobs[:, layout["w2_s_r0"] : layout["w2_s_r0"] + layout["w2_s_real"], :]
            .reshape(kk, st2, int(layout["ks2"]), C).transpose(2, 3).contiguous().view(torch.uint8).reshape(kk, -1)
        )
        w1 = dequant_mxfp4_torch(w1_p, w1_s, m1_r, m1_c, split_half_nibbles=False)
        w2 = dequant_mxfp4_torch(w2_p, w2_s, m2_r, m2_c, split_half_nibbles=False)
    else:
        w1 = dequant_mxfp4_torch(
            slice_blob_u8(blobs, layout["w1_p_off"], layout["w1_p_bytes"]),
            slice_blob_u8(blobs, layout["w1_s_off"], layout["w1_s_bytes"]),
            m1_r, m1_c, split_half_nibbles=False,
        )
        w2 = dequant_mxfp4_torch(
            slice_blob_u8(blobs, layout["w2_p_off"], layout["w2_p_bytes"]),
            slice_blob_u8(blobs, layout["w2_s_off"], layout["w2_s_bytes"]),
            m2_r, m2_c, split_half_nibbles=False,
        )
    if squeeze_0:
        return w1[0], w2[0]
    return w1, w2


def dequant_mxfp4_torch(
    packed_u8: torch.Tensor,
    scales_ue8m0_u8: torch.Tensor,
    rows: int,
    cols: int,
    split_half_nibbles: bool = False,
) -> torch.Tensor:
    """Dequantize MXFP4 tensor on TorchTPU to bfloat16 [..., rows, cols].

    Args:
      split_half_nibbles: If False (safetensors/OCP), lo=even col, hi=odd col.
        If True (GGML GGML_TYPE_MXFP4), within each 32-elem block (16 bytes),
        bytes 0..15 lo nibbles are elems 0..15 and hi nibbles are elems 16..31.
    """
    batch_shape = packed_u8.shape[:-1]
    if split_half_nibbles:
        p = packed_u8.reshape(*batch_shape, rows, cols // 32, 16)
        lo = _e2m1_nibbles_to_bf16(p & 0x0F)
        hi = _e2m1_nibbles_to_bf16((p >> 4) & 0x0F)
        w = torch.cat([lo, hi], dim=-1)  # [..., rows, cols // 32, 32]
    else:
        p = packed_u8.reshape(*batch_shape, rows, cols // 2)
        lo = _e2m1_nibbles_to_bf16(p & 0x0F)
        hi = _e2m1_nibbles_to_bf16((p >> 4) & 0x0F)
        w = torch.stack([lo, hi], dim=-1).reshape(*batch_shape, rows, cols // 32, 32)
    sc = _ue8m0_u8_to_bf16(scales_ue8m0_u8).reshape(*batch_shape, rows, cols // 32, 1)
    return (w * sc).reshape(*batch_shape, rows, cols)
