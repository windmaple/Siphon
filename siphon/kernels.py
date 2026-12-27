"""High-performance TPU v5e kernels for Siphon (Tokamax + torch.tpu + torch.compile).

Accelerates both prefill and decode across all 12 Siphon models while preserving
100% strict CPU-vs-TPU parity in `SIPHON_PRECISION=parity` mode:

  1. Dual precision modes (`SIPHON_PRECISION=fast|parity`, default `fast`):
       - `fast`: single-pass BF16 MXU (`medium`) + VMEM-fused INT4/INT8 dequant
         while keeping norms, routers, KV caches, and GDN/KDA states in FP32.
       - `parity`: IEEE FP32 (`highest`) set automatically by `siphon parity`.
  2. `torch.compile(backend="tpu")` fused INT4-g64 & INT8 linear projections
     (~7.6x faster than eager dequant+matmul on TPU v5e-1).
  3. Compiled batched-K INT4-g64 MoE decode (`eval_int4_g64_experts_decode_fast`)
     fusing gather + nibble unpack + SwiGLU + weighted sum into 1 XLA graph.
  4. Grouped `ragged_dot` MoE prefill (`eval_int4_g64_moe_ragged`) powered by
     `torch.tpu.ops.ragged_dot` or `tokamax.experimental.torch_tpu.ops.ragged_dot`
     (zero wasted FLOPs on non-routed tokens, zero mid-layer TPU sync stalls).
  5. Compiled batched dense-slab FFN (`eval_int4_g64_dense_slabs_fast`) for
     Gemma-4-31B-it (GeGLU) and Meta-Muse-Glimmer-1.5-30B (SwiGLU).
  6. Compiled chunkwise parallel WY-representation Gated DeltaNet prefill +
     compiled single-step GDN decode (eliminates the sequential Python token loop
     in Qwen4, Qwen3.6, Ornith, and Qwen3.8).
  7. Optional Tokamax Pallas Mosaic TPU bridge (`tokamax.experimental.torch_tpu.ops`:
     `ragged_dot`, `fused_moe`, `splash_attention`, `mhc`) + `torch.tpu.ops.splash_sdpa`.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Precision & compilation mode controls
# ---------------------------------------------------------------------------

def get_precision_mode() -> str:
    """Return 'fast' (default for inference) or 'parity' (strict IEEE-FP32)."""
    return os.environ.get("SIPHON_PRECISION", "fast").strip().lower()


def is_fast_mode() -> bool:
    return get_precision_mode() != "parity"


def is_compile_enabled() -> bool:
    return is_fast_mode() and os.environ.get("SIPHON_COMPILE", "1").strip() != "0"


def configure_tpu_precision(is_tpu: bool) -> None:
    """Configure TorchTPU matmul precision according to SIPHON_PRECISION."""
    if not is_tpu:
        return
    try:
        if is_fast_mode():
            torch.set_float32_matmul_precision("medium")
        else:
            torch.set_float32_matmul_precision("highest")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Lazy Tokamax / torch.tpu.ops discovery
# ---------------------------------------------------------------------------

_TOKAMAX_OPS: Any = None
_TOKAMAX_CHECKED: bool = False


def get_tokamax_ops() -> Any:
    """Lazily import `tokamax.experimental.torch_tpu.ops` if installed on TPU."""
    global _TOKAMAX_OPS, _TOKAMAX_CHECKED
    if not _TOKAMAX_CHECKED:
        _TOKAMAX_CHECKED = True
        if os.environ.get("SIPHON_DISABLE_TOKAMAX", "0") != "1":
            try:
                import tokamax.experimental.torch_tpu.ops as tk_ops  # type: ignore

                _TOKAMAX_OPS = tk_ops
            except Exception:
                _TOKAMAX_OPS = None
    return _TOKAMAX_OPS


def get_ragged_dot_fn() -> Optional[Callable]:
    """Return best TPU ragged_dot kernel (Tokamax Pallas Mosaic TPU first, then `torch.tpu.ops.ragged_dot`)."""
    pref = os.environ.get("SIPHON_RAGGED_DOT", "auto").strip().lower()
    if pref == "off":
        return None
    if pref in ("auto", "tokamax"):
        tk = get_tokamax_ops()
        if tk is not None and hasattr(tk, "ragged_dot"):
            return tk.ragged_dot
    tpu_mod = getattr(torch, "tpu", None)
    ops_mod = getattr(tpu_mod, "ops", None) if tpu_mod is not None else None
    fn = getattr(ops_mod, "ragged_dot", None) if ops_mod is not None else None
    if fn is not None:
        return fn
    return None


def get_splash_sdpa_fn() -> Optional[Callable]:
    """Return `torch.tpu.ops.splash_sdpa` if available on TPU."""
    if os.environ.get("SIPHON_DISABLE_SPLASH", "0") == "1":
        return None
    tpu_mod = getattr(torch, "tpu", None)
    ops_mod = getattr(tpu_mod, "ops", None) if tpu_mod is not None else None
    return getattr(ops_mod, "splash_sdpa", None) if ops_mod is not None else None


# ---------------------------------------------------------------------------
# Lazy `torch.compile(backend="tpu")` cache
# ---------------------------------------------------------------------------

_COMPILED_CACHE: Dict[str, Callable] = {}
_DYNAMO_CONFIGURED: bool = False


def _configure_dynamo() -> None:
    global _DYNAMO_CONFIGURED
    if not _DYNAMO_CONFIGURED:
        _DYNAMO_CONFIGURED = True
        try:
            torch._dynamo.config.cache_size_limit = 512
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = 4096
        except Exception:
            pass


def _get_compiled(key: str, fn: Callable, dev: torch.device) -> Callable:
    if dev.type != "tpu" or not is_compile_enabled():
        return fn
    _configure_dynamo()
    c = _COMPILED_CACHE.get(key)
    if c is None:
        c = torch.compile(fn, backend="tpu")
        _COMPILED_CACHE[key] = c
    return c


# ---------------------------------------------------------------------------
# 1. Fused INT8 & INT4-g64 dense linear kernels (`torch.compile(backend="tpu")`)
# ---------------------------------------------------------------------------

def _make_int8_linear_fn() -> Callable:
    def _fn(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        y = torch.matmul(x.to(torch.bfloat16), w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        return y * w_scale.to(torch.float32)
    return _fn


def int8_linear_fast(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """VMEM-fused BF16-MXU INT8 rowwise linear layer (chunked for large lm_head)."""
    out_dim, in_dim = int(w_q.shape[0]), int(w_q.shape[1])
    if out_dim <= 32768:
        fn = _get_compiled(f"int8_lin_{out_dim}_{in_dim}", _make_int8_linear_fn(), x.device)
        return fn(x, w_q, w_scale)
    parts = []
    for o0 in range(0, out_dim, 32768):
        o1 = min(out_dim, o0 + 32768)
        fn = _get_compiled(f"int8_lin_{o1 - o0}_{in_dim}", _make_int8_linear_fn(), x.device)
        parts.append(fn(x, w_q[o0:o1].contiguous(), w_scale[o0:o1].contiguous()))
    return torch.cat(parts, dim=-1)


def _make_int4_g64_linear_fn() -> Callable:
    def _fn(x: torch.Tensor, p_i32: torch.Tensor, s_bf16: torch.Tensor) -> torch.Tensor:
        # Even/odd nibble split avoids torch.stack(..., dim=-1) which triggers 64x TPU (8,128) tile padding!
        p_u8 = p_i32.view(torch.uint8)  # [rows, cols // 2]
        s_rep = s_bf16.repeat_interleave(32, dim=-1)  # [rows, cols // 2]
        lo = ((p_u8 & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
        hi = (((p_u8 >> 4) & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
        xb = x.to(torch.bfloat16)
        xe = xb[..., 0::2]
        xo = xb[..., 1::2]
        return (torch.matmul(xe, lo.transpose(-1, -2)) + torch.matmul(xo, hi.transpose(-1, -2))).to(torch.float32)
    return _fn


def int4_g64_linear_fast(
    x: torch.Tensor,
    p_i32: torch.Tensor,
    s_bf16: torch.Tensor,
    rows: int,
    cols: int,
    *,
    p_tiled: bool = False,
    s_tiled: bool = False,
) -> torch.Tensor:
    """VMEM-fused BF16-MXU INT4-g64 linear layer (zero TPU tile blowup, ~7.6x faster than eager)."""
    if rows <= 32768:
        p_2d = p_i32.reshape(rows, cols // 8) if p_tiled else p_i32
        s_2d = s_bf16.reshape(rows, cols // 64) if s_tiled else s_bf16
        fn = _get_compiled(f"int4_lin_{rows}_{cols}", _make_int4_g64_linear_fn(), x.device)
        return fn(x, p_2d, s_2d)
    parts = []
    for r0 in range(0, rows, 32768):
        r1 = min(rows, r0 + 32768)
        fn = _get_compiled(f"int4_lin_{r1 - r0}_{cols}", _make_int4_g64_linear_fn(), x.device)
        parts.append(fn(x, p_i32[r0:r1].contiguous(), s_bf16[r0:r1].contiguous()))
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# 2. Pure-int32 zero-split INT4-g64 blob helpers (ZERO view(uint8)/view(bf16)!)
# ---------------------------------------------------------------------------

def _extract_blob_i32_static(blob_i32: torch.Tensor, byte_off: int, byte_len: int) -> torch.Tensor:
    """Slice `[K, byte_len // 4]` int32 from `[K, rows, 128]` with ZERO bitwidth casts."""
    r0 = byte_off // 512
    n_rows = (byte_len + 511) // 512
    n_words = byte_len // 4
    k = blob_i32.shape[0]
    sub = blob_i32[:, r0 : r0 + n_rows, :]  # [K, n_rows, 128] int32
    if n_words == n_rows * 128:
        return sub.reshape(k, n_words)
    return sub.reshape(k, -1)[:, :n_words]


def _unpack_int4_g64_perm_i32(
    packed_i32: torch.Tensor, scales_i32: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    """Unpack `[K, rows * cols // 8]` int32 + `[K, rows * cols // 128]` int32 -> `[K, rows, cols]` bf16.

    Columns are ordered in 8-way nibble-plane order `[col 0::8, col 1::8, ..., col 7::8]`,
    matching `_perm_nibble8(x)`. Uses ONLY 32-bit int32 shifts + same-width `view(float32)`
    so TorchTPU compiles the entire gather+unpack+matmul into ONE XLA graph (zero `split_compiler`
    breaks, ~9x faster than `view(uint8)/view(bfloat16)`!).
    """
    k = packed_i32.shape[0]
    p = packed_i32.reshape(k, rows, cols // 8)
    s_lo = (scales_i32 << 16).view(torch.float32).to(torch.bfloat16)
    s_hi = (scales_i32 & -65536).view(torch.float32).to(torch.bfloat16)
    s_rep = torch.stack([s_lo, s_hi], dim=-1).reshape(k, rows, cols // 64).repeat_interleave(8, dim=-1)
    return torch.cat([(((p >> (4 * b)) & 0xF).to(torch.bfloat16) - 8.0) * s_rep for b in range(8)], dim=-1)


def _perm_nibble8(x: torch.Tensor) -> torch.Tensor:
    """Permute last dim of `x` to 8-way nibble-plane order matching `_unpack_int4_g64_perm_i32`."""
    return torch.cat([x[..., b::8] for b in range(8)], dim=-1)


# ---------------------------------------------------------------------------
# 3. Compiled Fused T=1 Batched-K INT4-g64 MoE Decode (ZERO split_compiler breaks)
# ---------------------------------------------------------------------------

def _make_moe_decode_fn(layout: dict, swiglu_limit: float) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    gu_p_off, gu_p_bytes = int(layout["gu_p_off"]), int(layout["gu_p_bytes"])
    gu_s_off, gu_s_bytes = int(layout["gu_s_off"]), int(layout["gu_s_bytes"])
    dn_p_off, dn_p_bytes = int(layout["dn_p_off"]), int(layout["dn_p_bytes"])
    dn_s_off, dn_s_bytes = int(layout["dn_s_off"]), int(layout["dn_s_bytes"])
    sxd_bytes = int(layout.get("sxd_bytes", 0))
    sxd_off = int(layout.get("sxd_off", 0))

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_b: torch.Tensor,
        top_w_f: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)  # [K, rows, 128]
        w_gu = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, gu_p_off, gu_p_bytes),
            _extract_blob_i32_static(blobs, gu_s_off, gu_s_bytes),
            2 * I,
            D,
        )  # [K, 2*I, D] bf16
        x_perm = _perm_nibble8(x_b.to(torch.bfloat16))
        gu_out = torch.einsum("kid,d->ki", w_gu, x_perm).to(torch.float32)
        g, u = gu_out[:, :I], gu_out[:, I:]
        if swiglu_limit > 0.0:
            g = torch.clamp(g, max=swiglu_limit)
            u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
        act_f = F.silu(g) * u
        if sxd_bytes > 0:
            inv_sxd = _extract_blob_i32_static(blobs, sxd_off, sxd_bytes).view(torch.float32).reshape(-1, I)
            act_f = act_f * inv_sxd
        w_dn = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, dn_p_off, dn_p_bytes),
            _extract_blob_i32_static(blobs, dn_s_off, dn_s_bytes),
            D,
            I,
        )  # [K, D, I] bf16
        a_perm = _perm_nibble8(act_f.to(torch.bfloat16))
        dn_out = torch.einsum("kdi,ki->kd", w_dn, a_perm).to(torch.float32)
        return (top_w_f.to(torch.float32).unsqueeze(-1) * dn_out).sum(dim=0)

    return _fn


def eval_int4_g64_experts_decode_fast(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Compiled single-graph batched-K INT4-g64 MoE decode on TPU v5e (auto-chunked for 400B+ models)."""
    if not isinstance(slot_ids, torch.Tensor):
        slot_ids = torch.tensor(list(slot_ids), dtype=torch.long, device=hbm_pool.device)
    K = int(slot_ids.shape[0])
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    # Cap unpacked BF16 w_gu [k_blk, 2*I, D] <= 96 MiB so 467B/754B models stay well inside 16 GiB HBM.
    w_gu_bytes_per_exp = 2 * I * D * 2
    max_k = max(1, (96 * 1024 * 1024) // max(1, w_gu_bytes_per_exp))
    key = (
        f"moe_dec_{D}_{I}_"
        f"{layout['gu_p_off']}_{layout['dn_p_off']}_{layout.get('sxd_bytes', 0)}_{swiglu_limit}"
    )
    fn = _get_compiled(key, _make_moe_decode_fn(layout, swiglu_limit), hbm_pool.device)
    if K <= max_k:
        return fn(hbm_pool, slot_ids, x_b, top_w_f)
    # Pick clean divisor <= max_k (prefer 2 or 1)
    k_blk = 2 if (max_k >= 2 and K % 2 == 0) else 1
    acc = fn(hbm_pool, slot_ids[0:k_blk], x_b, top_w_f[0:k_blk])
    for k0 in range(k_blk, K, k_blk):
        acc = acc + fn(hbm_pool, slot_ids[k0 : k0 + k_blk], x_b, top_w_f[k0 : k0 + k_blk])
    return acc


# ---------------------------------------------------------------------------
# 4. Compiled `ragged_dot` Grouped INT4-g64 MoE Prefill (Tokamax / torch.tpu)
# ---------------------------------------------------------------------------

_M_BUCKETS = (8, 16, 32, 64, 96, 128, 192, 256, 384, 512)


def _bucket_m(m: int) -> int:
    for b in _M_BUCKETS:
        if m <= b:
            return b
    return ((m + 63) // 64) * 64


def _make_moe_ragged_block_fn(layout: dict, swiglu_limit: float, ragged_dot_fn: Callable) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    gu_p_off, gu_p_bytes = int(layout["gu_p_off"]), int(layout["gu_p_bytes"])
    gu_s_off, gu_s_bytes = int(layout["gu_s_off"]), int(layout["gu_s_bytes"])
    dn_p_off, dn_p_bytes = int(layout["dn_p_off"]), int(layout["dn_p_bytes"])
    dn_s_off, dn_s_bytes = int(layout["dn_s_off"]), int(layout["dn_s_bytes"])
    sxd_bytes = int(layout.get("sxd_bytes", 0))
    sxd_off = int(layout.get("sxd_off", 0))

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,      # [G_blk] long
        x_sorted: torch.Tensor,      # [M_pad, D] bf16
        group_sizes: torch.Tensor,   # [G_blk] int32
        row_expert_idx: torch.Tensor,  # [M_pad] long (only used if sxd_bytes > 0)
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)  # [G_blk, rows, 128]
        # Pure-int32 zero-split unpack in 8-way nibble-plane order!
        x_perm = _perm_nibble8(x_sorted)
        w_gu = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, gu_p_off, gu_p_bytes),
            _extract_blob_i32_static(blobs, gu_s_off, gu_s_bytes),
            2 * I,
            D,
        ).transpose(1, 2).contiguous()  # [G_blk, D, 2*I] bf16

        gu = ragged_dot_fn(x_perm, w_gu, group_sizes).to(torch.float32)  # [M_pad, 2*I]
        g, u = gu[:, :I], gu[:, I:]
        if swiglu_limit > 0.0:
            g = torch.clamp(g, max=swiglu_limit)
            u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
        act = F.silu(g) * u
        if sxd_bytes > 0:
            inv_sxd_all = _extract_blob_i32_static(blobs, sxd_off, sxd_bytes).view(torch.float32).reshape(-1, I)
            act = act * inv_sxd_all.index_select(0, row_expert_idx)

        act_perm = _perm_nibble8(act.to(torch.bfloat16))
        w_dn = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, dn_p_off, dn_p_bytes),
            _extract_blob_i32_static(blobs, dn_s_off, dn_s_bytes),
            D,
            I,
        ).transpose(1, 2).contiguous()  # [G_blk, I, D] bf16

        return ragged_dot_fn(act_perm, w_dn, group_sizes).to(torch.float32)  # [M_pad, D]

    return _fn


def eval_int4_g64_moe_ragged(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    swiglu_limit: float = 0.0,
) -> Optional[torch.Tensor]:
    """Grouped `ragged_dot` MoE prefill on TPU v5e (returns None if ragged_dot unavailable)."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    rdot = get_ragged_dot_fn()
    if rdot is None:
        return None

    T, D = x_moe.shape
    I = int(layout["inter_size"])
    x_bf16 = x_moe.to(torch.bfloat16)

    # Group routed (token_idx, weight) by HBM slot_id on host (<0.05ms)
    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    unique_items = list(by_slot.items())
    if not unique_items:
        return torch.zeros((T, D), dtype=torch.float32, device=dev)

    top_w_np = top_w.to(torch.float32).cpu().numpy()

    # Cap block size G_blk so unpacked BF16 w_gu [G_blk, D, 2*I] stays <= 64 MiB HBM
    w_gu_bytes_per_exp = 2 * I * D * 2
    max_g_mem = max(1, (64 * 1024 * 1024) // max(1, w_gu_bytes_per_exp))
    # Pick clean static block size (1, 2, 4, 8, 16, 32)
    g_blk = 1
    for cand in (32, 16, 8, 4, 2, 1):
        if cand <= max_g_mem:
            g_blk = cand
            break

    key = (
        f"moe_rdot_{D}_{I}_{layout['gu_p_off']}_{layout['dn_p_off']}_"
        f"{layout.get('sxd_bytes', 0)}_{swiglu_limit}_{g_blk}"
    )
    block_fn = _get_compiled(key, _make_moe_ragged_block_fn(layout, swiglu_limit, rdot), dev)

    out = torch.zeros((T, D), dtype=torch.float32, device=dev)
    for c0 in range(0, len(unique_items), g_blk):
        chunk = unique_items[c0 : c0 + g_blk]
        sids = [sid for sid, _ in chunk]
        tok_list: List[int] = []
        w_list: List[float] = []
        gs_list: List[int] = []
        row_exp_list: List[int] = []
        for gi, (_, pairs) in enumerate(chunk):
            gs_list.append(len(pairs))
            for t_i, k_i in pairs:
                tok_list.append(t_i)
                w_list.append(float(top_w_np[t_i, k_i]))
                row_exp_list.append(gi)
        while len(sids) < g_blk:
            sids.append(sids[0])
            gs_list.append(0)

        m_real = len(tok_list)
        m_pad = _bucket_m(m_real)
        if m_pad > m_real:
            pad_n = m_pad - m_real
            tok_list.extend([0] * pad_n)
            w_list.extend([0.0] * pad_n)
            row_exp_list.extend([g_blk - 1] * pad_n)
            # Assign padded rows to last group (their output is multiplied by weight 0.0)
            gs_list[-1] += pad_n

        slot_t = torch.tensor(sids, dtype=torch.long, device=dev)
        tok_t = torch.tensor(tok_list, dtype=torch.long, device=dev)
        w_t = torch.tensor(w_list, dtype=torch.float32, device=dev)
        gs_t = torch.tensor(gs_list, dtype=torch.int32, device=dev)
        rexp_t = torch.tensor(row_exp_list, dtype=torch.long, device=dev)

        x_sorted = x_bf16.index_select(0, tok_t)  # [M_pad, D] bf16
        ye = block_fn(hbm_pool, slot_t, x_sorted, gs_t, rexp_t)  # [M_pad, D] f32
        out.index_add_(0, tok_t, ye * w_t.unsqueeze(-1))
        del slot_t, tok_t, w_t, gs_t, rexp_t, x_sorted, ye
        if g_blk <= 2 and len(unique_items) > 16 and (((c0 // g_blk) + 1) % 16 == 0):
            torch.accelerator.synchronize()

    return out


# ---------------------------------------------------------------------------
# 5. Compiled Batched Dense-Slab FFN (Gemma-4 GeGLU & Glimmer SwiGLU)
# ---------------------------------------------------------------------------

def _make_dense_slabs_fn(layout: dict, activation: str, single_slab: bool) -> Callable:
    D = int(layout["hidden_size"])
    S_i = int(layout["inter_size"])
    gu_p_off, gu_p_bytes = int(layout["gu_p_off"]), int(layout["gu_p_bytes"])
    gu_s_off, gu_s_bytes = int(layout["gu_s_off"]), int(layout["gu_s_bytes"])
    dn_p_off, dn_p_bytes = int(layout["dn_p_off"]), int(layout["dn_p_bytes"])
    dn_s_off, dn_s_bytes = int(layout["dn_s_off"]), int(layout["dn_s_bytes"])
    use_gelu = activation == "gelu_tanh"

    if single_slab:
        def _fn_single(hbm_pool: torch.Tensor, slot_ids: torch.Tensor, h_ffn: torch.Tensor) -> torch.Tensor:
            blobs = hbm_pool.index_select(0, slot_ids)  # [1, rows, 128]
            x_perm = _perm_nibble8(h_ffn.to(torch.bfloat16))  # [T, D]
            w_gu = _unpack_int4_g64_perm_i32(
                _extract_blob_i32_static(blobs, gu_p_off, gu_p_bytes),
                _extract_blob_i32_static(blobs, gu_s_off, gu_s_bytes),
                2 * S_i,
                D,
            )[0]  # [2*S_i, D]
            gu = torch.matmul(x_perm, w_gu.transpose(-1, -2)).to(torch.float32)  # [T, 2*S_i]
            g, u = gu[:, :S_i], gu[:, S_i:]
            act = (F.gelu(g, approximate="tanh") * u) if use_gelu else (F.silu(g) * u)
            a_perm = _perm_nibble8(act.to(torch.bfloat16))
            w_dn = _unpack_int4_g64_perm_i32(
                _extract_blob_i32_static(blobs, dn_p_off, dn_p_bytes),
                _extract_blob_i32_static(blobs, dn_s_off, dn_s_bytes),
                D,
                S_i,
            )[0]  # [D, S_i]
            return torch.matmul(a_perm, w_dn.transpose(-1, -2)).to(torch.float32)

        return _fn_single

    def _fn(hbm_pool: torch.Tensor, slot_ids: torch.Tensor, h_ffn: torch.Tensor) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)  # [S, rows, 128]
        x_perm = _perm_nibble8(h_ffn.to(torch.bfloat16))  # [T, D]
        w_gu = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, gu_p_off, gu_p_bytes),
            _extract_blob_i32_static(blobs, gu_s_off, gu_s_bytes),
            2 * S_i,
            D,
        )  # [S, 2*S_i, D] bf16
        gu = torch.einsum("td,sid->tsi", x_perm, w_gu).to(torch.float32)  # [T, S, 2*S_i]
        g, u = gu[..., :S_i], gu[..., S_i:]
        act = (F.gelu(g, approximate="tanh") * u) if use_gelu else (F.silu(g) * u)
        a_perm = _perm_nibble8(act.to(torch.bfloat16))
        w_dn = _unpack_int4_g64_perm_i32(
            _extract_blob_i32_static(blobs, dn_p_off, dn_p_bytes),
            _extract_blob_i32_static(blobs, dn_s_off, dn_s_bytes),
            D,
            S_i,
        )  # [S, D, S_i] bf16
        return torch.einsum("tsi,sdi->td", a_perm, w_dn).to(torch.float32)

    return _fn


def _make_dense_slabs_unrolled_fn(layout: dict, activation: str, n_slabs: int) -> Callable:
    D = int(layout["hidden_size"])
    S_i = int(layout["inter_size"])
    gu_p_off, gu_p_bytes = int(layout["gu_p_off"]), int(layout["gu_p_bytes"])
    gu_s_off, gu_s_bytes = int(layout["gu_s_off"]), int(layout["gu_s_bytes"])
    dn_p_off, dn_p_bytes = int(layout["dn_p_off"]), int(layout["dn_p_bytes"])
    dn_s_off, dn_s_bytes = int(layout["dn_s_off"]), int(layout["dn_s_bytes"])
    use_gelu = activation == "gelu_tanh"

    def _fn(hbm_pool: torch.Tensor, slot_ids: torch.Tensor, h_ffn: torch.Tensor) -> torch.Tensor:
        x_perm = _perm_nibble8(h_ffn.to(torch.bfloat16))  # [T, D]
        acc = None
        for s in range(n_slabs):
            blobs = hbm_pool.index_select(0, slot_ids[s : s + 1])  # [1, rows, 128]
            w_gu = _unpack_int4_g64_perm_i32(
                _extract_blob_i32_static(blobs, gu_p_off, gu_p_bytes),
                _extract_blob_i32_static(blobs, gu_s_off, gu_s_bytes),
                2 * S_i,
                D,
            )[0]  # [2*S_i, D]
            gu = torch.matmul(x_perm, w_gu.transpose(-1, -2)).to(torch.float32)  # [T, 2*S_i]
            g, u = gu[:, :S_i], gu[:, S_i:]
            act = (F.gelu(g, approximate="tanh") * u) if use_gelu else (F.silu(g) * u)
            a_perm = _perm_nibble8(act.to(torch.bfloat16))
            w_dn = _unpack_int4_g64_perm_i32(
                _extract_blob_i32_static(blobs, dn_p_off, dn_p_bytes),
                _extract_blob_i32_static(blobs, dn_s_off, dn_s_bytes),
                D,
                S_i,
            )[0]  # [D, S_i]
            term = torch.matmul(a_perm, w_dn.transpose(-1, -2)).to(torch.float32)
            acc = term if acc is None else (acc + term)
        assert acc is not None
        return acc

    return _fn


def eval_int4_g64_dense_slabs_fast(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int],
    h_ffn: torch.Tensor,
    layout: dict,
    *,
    activation: str = "silu",
    batch_size: int = 6,
) -> torch.Tensor:
    """Evaluate all dense FFN slabs via Mosaic TPU Pallas VMEM (colmajor) or compiled XLA."""
    dev = hbm_pool.device
    if layout.get("colmajor", False) and dev.type == "tpu":
        pal = eval_int4_g64_colmajor_dense_slabs_pallas(
            hbm_pool, slot_ids, h_ffn, layout, activation=activation
        )
        if pal is not None:
            return pal
    D = int(layout["hidden_size"])
    S_i = int(layout["inter_size"])
    n = len(slot_ids)
    slab_params = 2 * S_i * D
    if slab_params > 12_000_000 and n <= 8:
        # Unroll all slabs sequentially inside ONE compiled XLA graph (peak HBM = 1 slab, 1 launch/layer!).
        key = f"dense_slabs_unroll_{D}_{S_i}_{layout['gu_p_off']}_{layout['dn_p_off']}_{activation}_{n}"
        fn = _get_compiled(key, _make_dense_slabs_unrolled_fn(layout, activation, n), dev)
        idx_t = torch.tensor(list(slot_ids), dtype=torch.long, device=dev)
        return fn(hbm_pool, idx_t, h_ffn)

    eff_bs = 1 if slab_params > 12_000_000 else min(batch_size, n)
    single_slab = eff_bs == 1
    key = f"dense_slabs_{D}_{S_i}_{layout['gu_p_off']}_{layout['dn_p_off']}_{activation}_{int(single_slab)}"
    fn = _get_compiled(key, _make_dense_slabs_fn(layout, activation, single_slab), dev)

    if n <= eff_bs:
        idx_t = torch.tensor(list(slot_ids), dtype=torch.long, device=dev)
        return fn(hbm_pool, idx_t, h_ffn)
    acc = torch.zeros_like(h_ffn, dtype=torch.float32)
    for i0 in range(0, n, eff_bs):
        idx_t = torch.tensor(list(slot_ids[i0 : i0 + eff_bs]), dtype=torch.long, device=dev)
        acc = acc + fn(hbm_pool, idx_t, h_ffn)
    return acc


# ---------------------------------------------------------------------------
# 6. Compiled Chunkwise Parallel WY Gated DeltaNet + Compiled Decode Step
# ---------------------------------------------------------------------------

def _gdn_decode_step_impl(
    q: torch.Tensor,      # [1, hv, S]
    k: torch.Tensor,      # [1, hv, S]
    v: torch.Tensor,      # [1, hv, S]
    g: torch.Tensor,      # [1, hv] (exp(log_g))
    beta: torch.Tensor,   # [1, hv]
    st: torch.Tensor,     # [hv, S_v, S_k]
    inv_sqrt_s: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    qt, kt, vt, gt, bt = q[0], k[0], v[0], g[0], beta[0]
    sk = (st * kt.unsqueeze(1)).sum(dim=-1)
    delta = (vt - gt.unsqueeze(-1) * sk) * bt.unsqueeze(-1)
    st_new = gt[:, None, None] * st + delta.unsqueeze(-1) * kt.unsqueeze(1)
    ot = (st_new * qt.unsqueeze(1)).sum(dim=-1) * inv_sqrt_s
    return ot.unsqueeze(0), st_new


def _gdn_chunk_wy_impl(
    q: torch.Tensor,      # [T, hv, S] f32
    k: torch.Tensor,      # [T, hv, S] f32
    v: torch.Tensor,      # [T, hv, S] f32
    log_g: torch.Tensor,  # [T, hv] f32 (<= 0)
    beta: torch.Tensor,   # [T, hv] f32
    st: torch.Tensor,     # [hv, S_v, S_k] f32
    inv_sqrt_s: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise parallel WY-representation Gated DeltaNet (zero Python loops).

    Mathematically identical to the sequential recurrence:
      sk_t = S_{t-1} @ k_t
      delta_t = beta_t * (v_t - exp(log_g_t) * sk_t)
      S_t = exp(log_g_t) * S_{t-1} + outer(delta_t, k_t)
      o_t = (S_t @ q_t) * inv_sqrt_s
    """
    T, H, S = q.shape
    qh = q.transpose(0, 1)         # [H, T, S]
    kh = k.transpose(0, 1)         # [H, T, S]
    vh = v.transpose(0, 1)         # [H, T, S]
    bh = beta.transpose(0, 1)      # [H, T]
    lg = log_g.transpose(0, 1)     # [H, T]

    # Cumulative log-decay L[h, t] = sum_{j=0..t} log_g[h, j]
    L = torch.cumsum(lg, dim=-1)   # [H, T]
    idx = torch.arange(T, device=q.device)
    strict_lower = (idx.unsqueeze(1) > idx.unsqueeze(0)).unsqueeze(0)  # [1, T, T]
    lower_eq = (idx.unsqueeze(1) >= idx.unsqueeze(0)).unsqueeze(0)     # [1, T, T]

    # Clamp masked exponent differences to 0 before exp to avoid inf*0=NaN
    diff_L = L.unsqueeze(-1) - L.unsqueeze(-2)  # [H, T, T]: L_t - L_i
    gamma_strict = torch.where(strict_lower, torch.exp(torch.where(strict_lower, diff_L, torch.zeros_like(diff_L))), torch.zeros_like(diff_L))
    gamma_le = torch.where(lower_eq, torch.exp(torch.where(lower_eq, diff_L, torch.zeros_like(diff_L))), torch.zeros_like(diff_L))

    # Unit lower-triangular system: A[h, t, i] = I + (i < t) * beta_t * exp(L_t - L_i) * (k_t . k_i)
    kk = torch.matmul(kh, kh.transpose(-1, -2))  # [H, T, T]
    eye = torch.eye(T, dtype=torch.float32, device=q.device).unsqueeze(0)
    A = eye + bh.unsqueeze(-1) * gamma_strict * kk

    # RHS: beta_t * (v_t - exp(L_t) * (S_{-1} @ k_t))
    # st is [H, S_v, S_k], kh is [H, T, S_k] -> S_{-1} @ k_t = kh @ st^T -> [H, T, S_v]
    s_k = torch.matmul(kh, st.transpose(-1, -2))  # [H, T, S_v]
    exp_L = torch.exp(L)  # [H, T]
    rhs = bh.unsqueeze(-1) * (vh - exp_L.unsqueeze(-1) * s_k)  # [H, T, S_v]

    # Solve A @ Delta = rhs (unit lower triangular)
    delta = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)  # [H, T, S_v]

    # Outputs: O_inter + O_intra
    # O_inter = (exp(L_t) * q_t) @ S_{-1}^T -> [H, T, S_v]
    o_inter = torch.matmul(qh * exp_L.unsqueeze(-1), st.transpose(-1, -2))
    # O_intra = (gamma_le * (Q @ K^T)) @ Delta -> [H, T, S_v]
    qk = torch.matmul(qh, kh.transpose(-1, -2)) * gamma_le
    o_intra = torch.matmul(qk, delta)
    out = (o_inter + o_intra) * inv_sqrt_s  # [H, T, S_v]

    # Final state: S_end = exp(L_{T-1}) * S_{-1} + (Delta * exp(L_{T-1} - L_t))^T @ K
    L_last = L[:, -1:]  # [H, 1]
    decay_to_end = torch.exp(L_last - L)  # [H, T]
    delta_decayed = delta * decay_to_end.unsqueeze(-1)  # [H, T, S_v]
    st_new = torch.exp(L_last).unsqueeze(-1) * st + torch.matmul(delta_decayed.transpose(-1, -2), kh)  # [H, S_v, S_k]
    return out.transpose(0, 1), st_new


def gdn_recurrence_fast(
    q: torch.Tensor,       # [T, hv, S] f32
    k: torch.Tensor,       # [T, hv, S] f32
    v: torch.Tensor,       # [T, hv, S] f32
    log_g: torch.Tensor,   # [T, hv] f32 (log decay <= 0)
    beta: torch.Tensor,    # [T, hv] f32
    st: torch.Tensor,      # [hv, S_v, S_k] f32
    inv_sqrt_s: float,
    *,
    valid_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compiled GDN step (T=1) or exact chunkwise parallel WY-GDN (T>1, chunks of 64).

    When `valid_len < T` (padded single-pass prefill), positions `t >= valid_len`
    are masked with `log_g = 0, beta = 0` so `S_t = S_{t-1}` and `st_new` is
    mathematically identical to stopping at `valid_len`.
    """
    T = int(q.shape[0])
    dev = q.device
    if T == 1:
        fn = _get_compiled("gdn_decode_step", _gdn_decode_step_impl, dev)
        return fn(q, k, v, torch.exp(log_g), beta, st, inv_sqrt_s)

    if valid_len is not None and valid_len < T:
        vmask = (torch.arange(T, device=dev) < int(valid_len)).unsqueeze(-1)
        log_g = torch.where(vmask, log_g, torch.zeros_like(log_g))
        beta = torch.where(vmask, beta, torch.zeros_like(beta))

    wy_fn = _get_compiled("gdn_chunk_wy", _gdn_chunk_wy_impl, dev)
    if T <= 64:
        return wy_fn(q, k, v, log_g, beta, st, inv_sqrt_s)
    outs = []
    for t0 in range(0, T, 64):
        t1 = min(T, t0 + 64)
        oc, st = wy_fn(q[t0:t1], k[t0:t1], v[t0:t1], log_g[t0:t1], beta[t0:t1], st, inv_sqrt_s)
        outs.append(oc)
    return torch.cat(outs, dim=0), st


# ---------------------------------------------------------------------------
# 7. Compiled GQA Cached Attention & Splash SDPA Prefill
# ---------------------------------------------------------------------------

def _make_sdpa_gqa_cached_fn(n_head: int, n_kv: int, hd: int, is_swa: bool, scale: float) -> Callable:
    n_rep = n_head // n_kv

    def _fn(
        q: torch.Tensor,          # [T, n_head, hd]
        k_cache: torch.Tensor,    # [cap, n_kv, hd]
        v_cache: torch.Tensor,    # [cap, n_kv, hd]
        positions: torch.Tensor,  # [T]
        slot_ids: torch.Tensor,   # [cap]
    ) -> torch.Tensor:
        T = q.shape[0]
        cap = k_cache.shape[0]
        if is_swa:
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            mask = (key_pos >= 0) & (dist < cap)
        else:
            mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
        q_g = q.reshape(T, n_kv, n_rep, hd).to(torch.bfloat16)
        scores = torch.einsum("tgrd,sgd->tgrs", q_g, k_cache.to(torch.bfloat16)).to(torch.float32).reshape(T, n_head, cap)
        if scale != 1.0:
            scores = scores * scale
        scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
        out = torch.einsum("tgrs,sgd->tgrd", probs.reshape(T, n_kv, n_rep, cap), v_cache.to(torch.bfloat16)).to(torch.float32)
        return out.reshape(T, n_head * hd)

    return _fn


def sdpa_gqa_cached_fast(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    is_swa: bool,
    scale: float,
) -> torch.Tensor:
    """Compiled single-graph GQA cached attention (full or SWA ring-buffer) on TPU v5e."""
    n_head = int(q.shape[1])
    hd = int(q.shape[2])
    n_kv = int(k_cache.shape[1])
    key = f"sdpa_gqa_{n_head}_{n_kv}_{hd}_{int(is_swa)}_{scale:.8g}"
    fn = _get_compiled(key, _make_sdpa_gqa_cached_fn(n_head, n_kv, hd, is_swa, scale), q.device)
    return fn(q, k_cache, v_cache, positions, slot_ids)


# ---------------------------------------------------------------------------
# 8. Whole-block compiled Qwen3.6/Ornith GDN + Router/SharedExpert kernels
# ---------------------------------------------------------------------------

def _make_qwen36_gdn_block_fn(hk: int, hv: int, S: int, eps: float, is_decode: bool) -> Callable:
    qk_dim = hk * S
    v_dim = hv * S
    gdn_rep = hv // hk
    inv_sqrt_s = 1.0 / math.sqrt(S)

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        x: torch.Tensor,            # [T, D] f32
        attn_norm: torch.Tensor,    # [D] f32
        qkv_q: torch.Tensor,
        qkv_s: torch.Tensor,
        z_q: torch.Tensor,
        z_s: torch.Tensor,
        w_alpha: torch.Tensor,      # [hv, D] bf16
        w_beta: torch.Tensor,       # [hv, D] bf16
        conv1d: torch.Tensor,       # [conv_dim, 4] f32
        dt_bias: torch.Tensor,      # [hv] f32
        ssm_a: torch.Tensor,        # [hv] f32
        ssm_norm: torch.Tensor,     # [S] f32
        out_q: torch.Tensor,
        out_s: torch.Tensor,
        conv_hist: torch.Tensor,    # [3, conv_dim] f32
        gdn_st: torch.Tensor,       # [hv, S, S] f32
        vmask: torch.Tensor,        # [T, 1] bool (all True if unpadded)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        xf = x.to(torch.float32)
        h = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * attn_norm.to(torch.float32)
        hb = h.to(torch.bfloat16)

        qkv = _int8_mm(hb, qkv_q, qkv_s)
        z = _int8_mm(hb, z_q, z_s)
        a = torch.matmul(hb, w_alpha.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        b = torch.matmul(hb, w_beta.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

        ext = torch.cat([conv_hist, qkv], dim=0)
        conv_out = (
            ext[0:T] * conv1d[:, 0].unsqueeze(0)
            + ext[1 : T + 1] * conv1d[:, 1].unsqueeze(0)
            + ext[2 : T + 2] * conv1d[:, 2].unsqueeze(0)
            + ext[3 : T + 3] * conv1d[:, 3].unsqueeze(0)
        )
        conv_act = F.silu(conv_out)

        q = conv_act[:, :qk_dim].reshape(T, hk, S)
        k = conv_act[:, qk_dim : 2 * qk_dim].reshape(T, hk, S)
        v = conv_act[:, 2 * qk_dim :].reshape(T, hv, S)
        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + eps)
        q_exp = q.repeat(1, gdn_rep, 1)
        k_exp = k.repeat(1, gdn_rep, 1)

        v_a = a + dt_bias.to(torch.float32).unsqueeze(0)
        sp = torch.where(v_a > 20.0, v_a, torch.log1p(torch.exp(torch.clamp(v_a, max=20.0))))
        log_g = sp * ssm_a.to(torch.float32).unsqueeze(0)
        beta = torch.sigmoid(b)

        if is_decode:
            oc, st_new = _gdn_decode_step_impl(q_exp, k_exp, v, torch.exp(log_g), beta, gdn_st, inv_sqrt_s)
        else:
            log_g = torch.where(vmask, log_g, torch.zeros_like(log_g))
            beta = torch.where(vmask, beta, torch.zeros_like(beta))
            oc, st_new = _gdn_chunk_wy_impl(q_exp, k_exp, v, log_g, beta, gdn_st, inv_sqrt_s)

        oc_f = oc.to(torch.float32)
        oc_norm = (
            oc_f * torch.rsqrt(torch.mean(oc_f * oc_f, dim=-1, keepdim=True) + eps) * ssm_norm.reshape(1, 1, S)
        ) * F.silu(z.reshape(T, hv, S))
        y = _int8_mm(oc_norm.reshape(T, v_dim).to(torch.bfloat16), out_q, out_s)
        return x + y, ext, st_new

    return _fn


def qwen36_gdn_block_fast(
    x: torch.Tensor,
    layer: Any,
    conv_hist: torch.Tensor,
    gdn_st: torch.Tensor,
    *,
    hk: int,
    hv: int,
    S: int,
    eps: float,
    valid_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-graph compiled Qwen3.6/Ornith GDN block (norm+proj+conv+WY-GDN+out+residual)."""
    T = int(x.shape[0])
    dev = x.device
    is_decode = T == 1
    key = f"q36_gdn_{hk}_{hv}_{S}_{eps:.2g}_{int(is_decode)}"
    fn = _get_compiled(key, _make_qwen36_gdn_block_fn(hk, hv, S, eps, is_decode), dev)
    if valid_len < T:
        vmask = (torch.arange(T, device=dev) < valid_len).unsqueeze(-1)
    else:
        vmask = torch.ones((T, 1), dtype=torch.bool, device=dev)
    x_new, ext, st_new = fn(
        x,
        layer.attn_norm,
        layer.in_proj_qkv.q,
        layer.in_proj_qkv.scale,
        layer.in_proj_z.q,
        layer.in_proj_z.scale,
        layer.w_alpha,
        layer.w_beta,
        layer.conv1d,
        layer.dt_bias,
        layer.ssm_a,
        layer.ssm_norm,
        layer.out_proj.q,
        layer.out_proj.scale,
        conv_hist,
        gdn_st,
        vmask,
    )
    return x_new, ext[valid_len : valid_len + 3], st_new


def _make_qwen36_router_shared_fn(top_k: int, eps: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        x: torch.Tensor,
        post_attn_norm: torch.Tensor,
        router_w: torch.Tensor,
        sh_gate_q: torch.Tensor,
        sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor,
        sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor,
        sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.to(torch.float32)
        h2 = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * post_attn_norm.to(torch.float32)
        h2b = h2.to(torch.bfloat16)

        r_logits = torch.matmul(h2b, router_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        probs = torch.softmax(r_logits, dim=-1)
        top_w, top_idx = torch.topk(probs, top_k, dim=-1)
        top_w = top_w / (torch.sum(top_w, dim=-1, keepdim=True) + 1e-20)

        sh_act = F.silu(_int8_mm(h2b, sh_gate_q, sh_gate_s)) * _int8_mm(h2b, sh_up_q, sh_up_s)
        sh_y = _int8_mm(sh_act.to(torch.bfloat16), sh_down_q, sh_down_s)
        sg = (h2 * sh_gate_w.to(torch.float32).unsqueeze(0)).sum(dim=-1)
        sh_out = sh_y * torch.sigmoid(sg).unsqueeze(-1)
        return h2, top_w, top_idx, sh_out

    return _fn


def qwen36_router_shared_fast(
    x: torch.Tensor, layer: Any, *, top_k: int, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-graph compiled Qwen3.6/Ornith post-norm + TopK router + Shared Expert."""
    key = f"q36_rsh_{top_k}_{eps:.2g}"
    fn = _get_compiled(key, _make_qwen36_router_shared_fn(top_k, eps), x.device)
    return fn(
        x,
        layer.post_attn_norm,
        layer.router_w,
        layer.sh_gate.q,
        layer.sh_gate.scale,
        layer.sh_up.q,
        layer.sh_up.scale,
        layer.sh_down.q,
        layer.sh_down.scale,
        layer.sh_gate_w,
    )


def _make_qwen36_full_attn_qkv_fn(n_head: int, n_kv: int, hd: int, n_rot: int, theta: float, eps: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _rms(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        vf = v.to(torch.float32)
        return vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)

    def _rope(v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        half = n_rot // 2
        idx = torch.arange(0, n_rot, 2, dtype=torch.float32, device=v.device)
        freqs = 1.0 / (theta ** (idx / float(n_rot)))
        angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        x0 = v[..., :half]
        x1 = v[..., half:n_rot]
        return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin, v[..., n_rot:]], dim=-1)

    def _fn(
        x: torch.Tensor,
        attn_norm: torch.Tensor,
        q_q: torch.Tensor, q_s: torch.Tensor,
        k_q: torch.Tensor, k_s: torch.Tensor,
        v_q: torch.Tensor, v_s: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        hb = _rms(x, attn_norm).to(torch.bfloat16)
        qg = _int8_mm(hb, q_q, q_s).reshape(T, n_head, 2, hd)
        q_raw, gate_a = qg[:, :, 0, :], qg[:, :, 1, :]
        k_raw = _int8_mm(hb, k_q, k_s).reshape(T, n_kv, hd)
        v_raw = _int8_mm(hb, v_q, v_s).reshape(T, n_kv, hd)
        q = _rope(_rms(q_raw, q_norm.reshape(1, 1, hd)), positions)
        k = _rope(_rms(k_raw, k_norm.reshape(1, 1, hd)), positions)
        return q, k, v_raw, gate_a

    return _fn


def _make_qwen36_full_attn_out_fn() -> Callable:
    def _fn(
        x: torch.Tensor,
        attn_out: torch.Tensor,
        gate_a: torch.Tensor,
        o_q: torch.Tensor,
        o_s: torch.Tensor,
    ) -> torch.Tensor:
        T = attn_out.shape[0]
        gated = (attn_out * torch.sigmoid(gate_a)).reshape(T, -1).to(torch.bfloat16)
        y = torch.matmul(gated, o_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * o_s.to(torch.float32)
        return x + y

    return _fn


def qwen36_full_attn_qkv_rope_fast(
    x: torch.Tensor, layer: Any, positions: torch.Tensor, *, n_head: int, n_kv: int, hd: int, n_rot: int, theta: float, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"q36_fa_qkv_{n_head}_{n_kv}_{hd}_{n_rot}_{theta:.3g}_{eps:.2g}"
    fn = _get_compiled(key, _make_qwen36_full_attn_qkv_fn(n_head, n_kv, hd, n_rot, theta, eps), x.device)
    return fn(
        x, layer.attn_norm,
        layer.q_proj.q, layer.q_proj.scale,
        layer.k_proj.q, layer.k_proj.scale,
        layer.v_proj.q, layer.v_proj.scale,
        layer.q_norm, layer.k_norm, positions,
    )


def qwen36_full_attn_out_fast(
    x: torch.Tensor, attn_out: torch.Tensor, gate_a: torch.Tensor, layer: Any
) -> torch.Tensor:
    key = f"q36_fa_out_{layer.o_proj.q.shape[0]}_{layer.o_proj.q.shape[1]}"
    fn = _get_compiled(key, _make_qwen36_full_attn_out_fn(), x.device)
    return fn(x, attn_out, gate_a, layer.o_proj.q, layer.o_proj.scale)


# ---------------------------------------------------------------------------
# 10. Whole-block compiled Gemma-4 Attention + Post-FFN kernels
# ---------------------------------------------------------------------------

def _int4_g64_mm_inline(xb: torch.Tensor, p_i32: torch.Tensor, s_bf16: torch.Tensor) -> torch.Tensor:
    p_u8 = p_i32.view(torch.uint8)
    s_rep = s_bf16.repeat_interleave(32, dim=-1)
    lo = ((p_u8 & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
    hi = (((p_u8 >> 4) & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
    return (torch.matmul(xb[..., 0::2], lo.transpose(-1, -2)) + torch.matmul(xb[..., 1::2], hi.transpose(-1, -2))).to(torch.float32)


def _make_gemma4_attn_qkv_fn(n_head: int, n_kv: int, hd: int, has_wv: bool, eps: float) -> Callable:
    half = hd // 2

    def _rms(v: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
        vf = v.to(torch.float32)
        y = vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps)
        return y * w.to(torch.float32) if w is not None else y

    def _rope_half(v: torch.Tensor, positions: torch.Tensor, inv_f: torch.Tensor) -> torch.Tensor:
        freqs = positions.to(torch.float32).unsqueeze(-1) * inv_f.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = torch.cos(emb).unsqueeze(1)
        sin = torch.sin(emb).unsqueeze(1)
        rot_h = torch.cat([-v[..., half:], v[..., :half]], dim=-1)
        return (v * cos) + (rot_h * sin)

    if has_wv:
        def _fn(
            x: torch.Tensor, in_ln: torch.Tensor,
            wq_p: torch.Tensor, wq_s: torch.Tensor,
            wk_p: torch.Tensor, wk_s: torch.Tensor,
            wv_p: torch.Tensor, wv_s: torch.Tensor,
            q_norm: torch.Tensor, k_norm: torch.Tensor,
            positions: torch.Tensor, inv_f: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            T = x.shape[0]
            hb = _rms(x, in_ln).to(torch.bfloat16)
            q = _int4_g64_mm_inline(hb, wq_p, wq_s).reshape(T, n_head, hd)
            k_raw = _int4_g64_mm_inline(hb, wk_p, wk_s).reshape(T, n_kv, hd)
            v_raw = _int4_g64_mm_inline(hb, wv_p, wv_s).reshape(T, n_kv, hd)
            q = _rope_half(_rms(q, q_norm.reshape(1, 1, hd)), positions, inv_f)
            k = _rope_half(_rms(k_raw, k_norm.reshape(1, 1, hd)), positions, inv_f)
            v = _rms(v_raw, None)
            return q, k, v

        return _fn

    def _fn_k_eq_v(
        x: torch.Tensor, in_ln: torch.Tensor,
        wq_p: torch.Tensor, wq_s: torch.Tensor,
        wk_p: torch.Tensor, wk_s: torch.Tensor,
        q_norm: torch.Tensor, k_norm: torch.Tensor,
        positions: torch.Tensor, inv_f: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        hb = _rms(x, in_ln).to(torch.bfloat16)
        q = _int4_g64_mm_inline(hb, wq_p, wq_s).reshape(T, n_head, hd)
        k_raw = _int4_g64_mm_inline(hb, wk_p, wk_s).reshape(T, n_kv, hd)
        q = _rope_half(_rms(q, q_norm.reshape(1, 1, hd)), positions, inv_f)
        k = _rope_half(_rms(k_raw, k_norm.reshape(1, 1, hd)), positions, inv_f)
        v = _rms(k_raw, None)
        return q, k, v

    return _fn_k_eq_v


def gemma4_attn_qkv_rope_fast(
    x: torch.Tensor, layer: Any, positions: torch.Tensor, inv_f: torch.Tensor, *, n_head: int, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    has_wv = layer.wv is not None
    key = f"g4_qkv_{n_head}_{layer.n_kv}_{layer.head_dim}_{int(has_wv)}_{eps:.2g}"
    fn = _get_compiled(key, _make_gemma4_attn_qkv_fn(n_head, layer.n_kv, layer.head_dim, has_wv, eps), x.device)
    if has_wv:
        return fn(
            x, layer.input_layernorm,
            layer.wq.p, layer.wq.s, layer.wk.p, layer.wk.s, layer.wv.p, layer.wv.s,
            layer.q_norm, layer.k_norm, positions, inv_f,
        )
    return fn(
        x, layer.input_layernorm,
        layer.wq.p, layer.wq.s, layer.wk.p, layer.wk.s,
        layer.q_norm, layer.k_norm, positions, inv_f,
    )


def _make_gemma4_attn_post_fn(eps: float) -> Callable:
    def _rms(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        vf = v.to(torch.float32)
        return vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)

    def _fn(
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        wo_p: torch.Tensor,
        wo_s: torch.Tensor,
        post_attn_ln: torch.Tensor,
        pre_ffn_ln: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proj = _int4_g64_mm_inline(attn_out.to(torch.bfloat16), wo_p, wo_s)
        x = residual + _rms(proj, post_attn_ln)
        h_ffn = _rms(x, pre_ffn_ln)
        return x, h_ffn

    return _fn


def gemma4_attn_post_ffn_prep_fast(
    residual: torch.Tensor, attn_out: torch.Tensor, layer: Any, *, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = f"g4_apost_{layer.wo.rows}_{layer.wo.cols}_{eps:.2g}"
    fn = _get_compiled(key, _make_gemma4_attn_post_fn(eps), residual.device)
    return fn(
        residual, attn_out, layer.wo.p, layer.wo.s, layer.post_attention_layernorm, layer.pre_feedforward_layernorm
    )


def _make_gemma4_ffn_post_fn(eps: float) -> Callable:
    def _fn(
        residual: torch.Tensor,
        ffn_acc: torch.Tensor,
        post_ffn_ln: torch.Tensor,
        layer_scalar: torch.Tensor,
    ) -> torch.Tensor:
        vf = ffn_acc.to(torch.float32)
        nrm = vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps) * post_ffn_ln.to(torch.float32)
        return (residual + nrm) * layer_scalar

    return _fn


def gemma4_ffn_post_fast(
    residual: torch.Tensor, ffn_acc: torch.Tensor, layer: Any, *, eps: float
) -> torch.Tensor:
    key = f"g4_fpost_{eps:.2g}"
    fn = _get_compiled(key, _make_gemma4_ffn_post_fn(eps), residual.device)
    return fn(residual, ffn_acc, layer.post_feedforward_layernorm, layer.layer_scalar)


# ---------------------------------------------------------------------------
# 10b. Whole-block compiled Meta Muse-Glimmer 1.5 Attention + Post-FFN kernels
# ---------------------------------------------------------------------------

def _make_glimmer_attn_qkv_fn(n_head: int, n_kv: int, hd: int, is_swa: bool, rope_base: float, eps: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _rms(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        vf = v.to(torch.float32)
        return vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)

    def _rope_interleaved(v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(0, hd, 2, dtype=torch.float32, device=v.device)
        freqs = 1.0 / (rope_base ** (idx / float(hd)))
        ang = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        cos = torch.cos(ang).unsqueeze(1)
        sin = torch.sin(ang).unsqueeze(1)
        ev, od = v[..., 0::2], v[..., 1::2]
        return torch.stack([ev * cos - od * sin, ev * sin + od * cos], dim=-1).reshape_as(v)

    def _fn(
        res: torch.Tensor,
        attn_norm: torch.Tensor,
        wq_q: torch.Tensor, wq_s: torch.Tensor,
        wk_q: torch.Tensor, wk_s: torch.Tensor,
        wv_q: torch.Tensor, wv_s: torch.Tensor,
        wg_q: torch.Tensor, wg_s: torch.Tensor,
        q_norm: torch.Tensor, k_norm: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = res.shape[0]
        hb = _rms(res, attn_norm).to(torch.bfloat16)
        q_raw = _int8_mm(hb, wq_q, wq_s).reshape(T, n_head, hd)
        k_raw = _int8_mm(hb, wk_q, wk_s).reshape(T, n_kv, hd)
        v_raw = _int8_mm(hb, wv_q, wv_s).reshape(T, n_kv, hd)
        gate_a = _int8_mm(hb, wg_q, wg_s)
        q = _rms(q_raw, q_norm.reshape(1, 1, hd))
        k = _rms(k_raw, k_norm.reshape(1, 1, hd))
        if is_swa:
            q = _rope_interleaved(q, positions)
            k = _rope_interleaved(k, positions)
        return q, k, v_raw, gate_a

    return _fn


def glimmer_attn_qkv_rope_fast(
    res: torch.Tensor, layer: Any, positions: torch.Tensor, *, n_head: int, n_kv: int, hd: int, rope_base: float, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"glim_qkv_{n_head}_{n_kv}_{hd}_{int(layer.is_swa)}_{rope_base:.3g}_{eps:.2g}"
    fn = _get_compiled(key, _make_glimmer_attn_qkv_fn(n_head, n_kv, hd, layer.is_swa, rope_base, eps), res.device)
    return fn(
        res, layer.attn_norm,
        layer.wq.q, layer.wq.scale,
        layer.wk.q, layer.wk.scale,
        layer.wv.q, layer.wv.scale,
        layer.wgate.q, layer.wgate.scale,
        layer.q_norm, layer.k_norm, positions,
    )


def _make_glimmer_attn_post_fn(post_eps: float, rms_eps: float) -> Callable:
    def _rms(v: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        vf = v.to(torch.float32)
        return vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)

    def _fn(
        res: torch.Tensor,
        attn_out: torch.Tensor,
        gate_a: torch.Tensor,
        wo_q: torch.Tensor, wo_s: torch.Tensor,
        post_attn_norm: torch.Tensor,
        ffn_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gated = (attn_out * torch.sigmoid(gate_a)).to(torch.bfloat16)
        branch = torch.matmul(gated, wo_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * wo_s.to(torch.float32)
        res_new = res + _rms(branch, post_attn_norm, post_eps)
        h_ffn = _rms(res_new, ffn_norm, rms_eps)
        return res_new, h_ffn

    return _fn


def glimmer_attn_post_ffn_prep_fast(
    res: torch.Tensor, attn_out: torch.Tensor, gate_a: torch.Tensor, layer: Any, *, post_eps: float, rms_eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = f"glim_apost_{layer.wo.q.shape[0]}_{layer.wo.q.shape[1]}_{post_eps:.2g}_{rms_eps:.2g}"
    fn = _get_compiled(key, _make_glimmer_attn_post_fn(post_eps, rms_eps), res.device)
    return fn(res, attn_out, gate_a, layer.wo.q, layer.wo.scale, layer.post_attn_norm, layer.ffn_norm)


def _make_glimmer_ffn_post_fn(post_eps: float) -> Callable:
    def _fn(res: torch.Tensor, ffn_acc: torch.Tensor, post_ffw_norm: torch.Tensor) -> torch.Tensor:
        vf = ffn_acc.to(torch.float32)
        return res + vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + post_eps) * post_ffw_norm.to(torch.float32)

    return _fn


def glimmer_ffn_post_fast(res: torch.Tensor, ffn_acc: torch.Tensor, layer: Any, *, post_eps: float) -> torch.Tensor:
    key = f"glim_fpost_{post_eps:.2g}"
    fn = _get_compiled(key, _make_glimmer_ffn_post_fn(post_eps), res.device)
    return fn(res, ffn_acc, layer.post_ffw_norm)


# ---------------------------------------------------------------------------
# 10. Compiled Ling-3.2 KDA Recurrence
# ---------------------------------------------------------------------------

def _kda_decode_step_impl(
    q: torch.Tensor,      # [1, H, hd]
    k: torch.Tensor,      # [1, H, hd]
    v: torch.Tensor,      # [1, H, hd]
    decay: torch.Tensor,  # [1, H, hd]
    beta: torch.Tensor,   # [1, H]
    S: torch.Tensor,      # [H, hd_k, hd_v]
) -> Tuple[torch.Tensor, torch.Tensor]:
    S_new = S * decay[0].unsqueeze(-1)
    kt, vt, qt = k[0], v[0], q[0]
    pred = (S_new * kt.unsqueeze(-1)).sum(dim=1)
    delta = beta[0].unsqueeze(-1) * (vt - pred)
    S_new = S_new + kt.unsqueeze(-1) * delta.unsqueeze(1)
    ot = (S_new * qt.unsqueeze(-1)).sum(dim=1)
    return ot.unsqueeze(0), S_new


def _make_kda_scan_fn(chunk_t: int) -> Callable:
    def _fn(
        q: torch.Tensor,      # [chunk_t, H, hd]
        k: torch.Tensor,      # [chunk_t, H, hd]
        v: torch.Tensor,      # [chunk_t, H, hd]
        decay: torch.Tensor,  # [chunk_t, H, hd]
        beta: torch.Tensor,   # [chunk_t, H]
        S: torch.Tensor,      # [H, hd, hd]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outs = []
        cur = S
        for t in range(chunk_t):
            cur = cur * decay[t].unsqueeze(-1)
            kt, vt, qt = k[t], v[t], q[t]
            pred = (cur * kt.unsqueeze(-1)).sum(dim=1)
            delta = beta[t].unsqueeze(-1) * (vt - pred)
            cur = cur + kt.unsqueeze(-1) * delta.unsqueeze(1)
            outs.append((cur * qt.unsqueeze(-1)).sum(dim=1))
        return torch.stack(outs, dim=0), cur

    return _fn


def kda_recurrence_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compiled KDA decode step (T=1) or compiled unrolled chunk scan (T>1, chunks of 16)."""
    T = int(q.shape[0])
    dev = q.device
    if T == 1:
        fn = _get_compiled("kda_dec_1", _kda_decode_step_impl, dev)
        return fn(q, k, v, decay, beta, S)
    outs = []
    cur = S
    pos = 0
    while pos < T:
        rem = T - pos
        step = 16 if rem >= 16 else (8 if rem >= 8 else (4 if rem >= 4 else (2 if rem >= 2 else 1)))
        fn = _get_compiled(f"kda_scan_{step}", _make_kda_scan_fn(step), dev)
        oc, cur = fn(
            q[pos : pos + step], k[pos : pos + step], v[pos : pos + step],
            decay[pos : pos + step], beta[pos : pos + step], cur,
        )
        outs.append(oc)
        pos += step
    return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)), cur


# ---------------------------------------------------------------------------
# 12. Pure-int32 Zero-Split NVFP4 / MXFP8 / MXFP4 MoE Kernels
#     (Inkling-2-Mini NVFP4 + MXFP8, Mistral-5-NemoChonk-Nano MXFP4)
# ---------------------------------------------------------------------------

def _e2m1_i32_to_bf16(n: torch.Tensor) -> torch.Tensor:
    """Branchless pure-int32 FP4 E2M1 nibble (0..15) -> bfloat16 (zero bitwidth casts)."""
    sign_bits = (n & 8) << 28
    mag = n & 7
    norm_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
    mag_bits = torch.where(mag < 2, mag * 0x3F000000, norm_bits)
    return (sign_bits | mag_bits).view(torch.float32).to(torch.bfloat16)


def _e4m3_i32_to_bf16(b: torch.Tensor) -> torch.Tensor:
    """Branchless pure-int32 FP8 E4M3FN byte (0..255) -> bfloat16 (zero bitwidth casts)."""
    sign_bit = (b & 0x80) << 24
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    norm = (sign_bit | ((exp + 120) << 23) | (mant << 20)).view(torch.float32)
    sub = mant.to(torch.float32) * (1.0 / 512.0)
    sub = torch.where((b & 0x80) != 0, -sub, sub)
    val = torch.where(exp == 0, sub, norm)
    val = torch.where((b & 0x7F) == 0x7F, torch.zeros_like(val), val)
    return val.to(torch.bfloat16)


def _ue8m0_i32_to_bf16(e: torch.Tensor) -> torch.Tensor:
    """Branchless pure-int32 UE8M0 byte (0..255) -> bfloat16 power-of-two scale."""
    valid = (e > 0) & (e < 255)
    return torch.where(valid, e << 23, torch.zeros_like(e)).view(torch.float32).to(torch.bfloat16)


def _perm_byte4(x: torch.Tensor) -> torch.Tensor:
    """Permute last dim of `x` to 4-way byte-plane order matching `_unpack_mxfp8_perm_i32`."""
    return torch.cat([x[..., j::4] for j in range(4)], dim=-1)


def _unpack_nvfp4_perm_i32(
    packed_i32: torch.Tensor,
    scales_i32: torch.Tensor,
    outer_f32: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Unpack NVFP4 (E2M1 + group-16 E4M3FN + outer) -> `[K, rows, cols]` bf16 in `_perm_nibble8` order."""
    k = packed_i32.shape[0]
    p = packed_i32.reshape(k, rows, cols // 8)
    s_bytes = [_e4m3_i32_to_bf16((scales_i32 >> (8 * j)) & 0xFF) for j in range(4)]
    sc = torch.stack(s_bytes, dim=-1).reshape(k, rows, cols // 16)
    s_rep = (sc * outer_f32.to(torch.bfloat16).reshape(k, 1, 1)).repeat_interleave(2, dim=-1)
    return torch.cat([_e2m1_i32_to_bf16((p >> (4 * b)) & 0xF) * s_rep for b in range(8)], dim=-1)


def _unpack_mxfp8_perm_i32(
    weights_i32: torch.Tensor,
    scales_i32: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Unpack MXFP8 (E4M3FN + group-32 UE8M0) -> `[K, rows, cols]` bf16 in `_perm_byte4` order."""
    k = weights_i32.shape[0]
    w = weights_i32.reshape(k, rows, cols // 4)
    s_bytes = [_ue8m0_i32_to_bf16((scales_i32 >> (8 * j)) & 0xFF) for j in range(4)]
    sc = torch.stack(s_bytes, dim=-1).reshape(k, rows, cols // 32)
    s_rep = sc.repeat_interleave(8, dim=-1)
    return torch.cat([_e4m3_i32_to_bf16((w >> (8 * j)) & 0xFF) * s_rep for j in range(4)], dim=-1)


def _unpack_mxfp4_perm_i32(
    packed_i32: torch.Tensor,
    scales_i32: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Unpack OCP MXFP4 (E2M1 + group-32 UE8M0) -> `[K, rows, cols]` bf16 in `_perm_nibble8` order."""
    k = packed_i32.shape[0]
    p = packed_i32.reshape(k, rows, cols // 8)
    s_bytes = [_ue8m0_i32_to_bf16((scales_i32 >> (8 * j)) & 0xFF) for j in range(4)]
    sc = torch.stack(s_bytes, dim=-1).reshape(k, rows, cols // 32)
    s_rep = sc.repeat_interleave(4, dim=-1)
    return torch.cat([_e2m1_i32_to_bf16((p >> (4 * b)) & 0xF) * s_rep for b in range(8)], dim=-1)


def _situ_f32(g: torch.Tensor, u: torch.Tensor, beta: float, lb: float) -> torch.Tensor:
    return (beta * torch.tanh(g / beta) * torch.sigmoid(g)) * (lb * torch.tanh(u / lb))


def _clamped_relu2_f32(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    c = clamp_scale * torch.tanh(F.relu(x) / clamp_scale)
    return c * c


def _make_nvfp4_decode_fn(layout: dict, situ_beta: float, situ_lb: float) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    w13_p_off, w13_p_bytes = int(layout["w13_p_off"]), int(layout["w13_p_bytes"])
    w13_s_off, w13_s_bytes = int(layout["w13_s_off"]), int(layout["w13_s_bytes"])
    w2_p_off, w2_p_bytes = int(layout["w2_p_off"]), int(layout["w2_p_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_b: torch.Tensor,
        top_w_f: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        hdr = blobs[:, 0, 0:2].view(torch.float32)  # [K, 2]
        w13 = _unpack_nvfp4_perm_i32(
            _extract_blob_i32_static(blobs, w13_p_off, w13_p_bytes),
            _extract_blob_i32_static(blobs, w13_s_off, w13_s_bytes),
            hdr[:, 0],
            2 * I,
            D,
        )
        x_perm = _perm_nibble8(x_b.to(torch.bfloat16))
        gu = torch.einsum("kid,d->ki", w13, x_perm).to(torch.float32)
        act = _situ_f32(gu[:, 0::2], gu[:, 1::2], situ_beta, situ_lb)
        w2 = _unpack_nvfp4_perm_i32(
            _extract_blob_i32_static(blobs, w2_p_off, w2_p_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            hdr[:, 1],
            D,
            I,
        )
        a_perm = _perm_nibble8(act.to(torch.bfloat16))
        dn = torch.einsum("kdi,ki->kd", w2, a_perm).to(torch.float32)
        return (top_w_f.to(torch.float32).unsqueeze(-1) * dn).sum(dim=0)

    return _fn


def eval_nvfp4_experts_decode_fast(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> torch.Tensor:
    """Compiled pure-int32 batched-K NVFP4 MoE decode (Inkling-2-Mini L0..19)."""
    if not isinstance(slot_ids, torch.Tensor):
        slot_ids = torch.tensor(list(slot_ids), dtype=torch.long, device=hbm_pool.device)
    D, I = int(layout["hidden_size"]), int(layout["inter_size"])
    key = f"nvfp4_dec_{D}_{I}_{situ_beta:.3g}_{situ_lb:.3g}"
    fn = _get_compiled(key, _make_nvfp4_decode_fn(layout, situ_beta, situ_lb), hbm_pool.device)
    return fn(hbm_pool, slot_ids, x_b, top_w_f)


def _make_nvfp4_ragged_block_fn(layout: dict, situ_beta: float, situ_lb: float, rdot: Callable) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    w13_p_off, w13_p_bytes = int(layout["w13_p_off"]), int(layout["w13_p_bytes"])
    w13_s_off, w13_s_bytes = int(layout["w13_s_off"]), int(layout["w13_s_bytes"])
    w2_p_off, w2_p_bytes = int(layout["w2_p_off"]), int(layout["w2_p_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_sorted: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        hdr = blobs[:, 0, 0:2].view(torch.float32)
        x_perm = _perm_nibble8(x_sorted)
        w13 = _unpack_nvfp4_perm_i32(
            _extract_blob_i32_static(blobs, w13_p_off, w13_p_bytes),
            _extract_blob_i32_static(blobs, w13_s_off, w13_s_bytes),
            hdr[:, 0],
            2 * I,
            D,
        ).transpose(1, 2).contiguous()
        gu = rdot(x_perm, w13, group_sizes).to(torch.float32)
        act = _situ_f32(gu[:, 0::2], gu[:, 1::2], situ_beta, situ_lb)
        act_perm = _perm_nibble8(act.to(torch.bfloat16))
        w2 = _unpack_nvfp4_perm_i32(
            _extract_blob_i32_static(blobs, w2_p_off, w2_p_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            hdr[:, 1],
            D,
            I,
        ).transpose(1, 2).contiguous()
        return rdot(act_perm, w2, group_sizes).to(torch.float32)

    return _fn


def eval_nvfp4_moe_ragged(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> Optional[torch.Tensor]:
    """Grouped Tokamax `ragged_dot` NVFP4 MoE prefill on TPU v5e."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    rdot = get_ragged_dot_fn()
    if rdot is None:
        return None
    T, D = x_moe.shape
    I = int(layout["inter_size"])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    unique_items = list(by_slot.items())
    if not unique_items:
        return torch.zeros((T, D), dtype=torch.float32, device=dev)
    top_w_np = top_w.to(torch.float32).cpu().numpy()

    w13_bytes = 2 * I * D * 2
    max_g = max(1, (96 * 1024 * 1024) // max(1, w13_bytes))
    g_blk = 1
    for cand in (16, 8, 4, 2, 1):
        if cand <= max_g:
            g_blk = cand
            break

    key = f"nvfp4_rdot_{D}_{I}_{situ_beta:.3g}_{situ_lb:.3g}_{g_blk}"
    block_fn = _get_compiled(key, _make_nvfp4_ragged_block_fn(layout, situ_beta, situ_lb, rdot), dev)
    out = torch.zeros((T, D), dtype=torch.float32, device=dev)
    for c0 in range(0, len(unique_items), g_blk):
        chunk = unique_items[c0 : c0 + g_blk]
        sids = [sid for sid, _ in chunk]
        tok_list: List[int] = []
        w_list: List[float] = []
        gs_list: List[int] = []
        for _, pairs in chunk:
            gs_list.append(len(pairs))
            for t_i, k_i in pairs:
                tok_list.append(t_i)
                w_list.append(float(top_w_np[t_i, k_i]))
        while len(sids) < g_blk:
            sids.append(sids[0])
            gs_list.append(0)
        m_real = len(tok_list)
        m_pad = _bucket_m(m_real)
        if m_pad > m_real:
            pad_n = m_pad - m_real
            tok_list.extend([0] * pad_n)
            w_list.extend([0.0] * pad_n)
            gs_list[-1] += pad_n
        slot_t = torch.tensor(sids, dtype=torch.long, device=dev)
        tok_t = torch.tensor(tok_list, dtype=torch.long, device=dev)
        w_t = torch.tensor(w_list, dtype=torch.float32, device=dev)
        gs_t = torch.tensor(gs_list, dtype=torch.int32, device=dev)
        ye = block_fn(hbm_pool, slot_t, x_bf16.index_select(0, tok_t), gs_t)
        out.index_add_(0, tok_t, ye * w_t.unsqueeze(-1))
        del slot_t, tok_t, w_t, gs_t, ye
    if len(unique_items) > g_blk * 2:
        torch.accelerator.synchronize()
    return out


def _make_mxfp8_decode_fn(layout: dict, situ_beta: float, situ_lb: float) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    w13_w_off, w13_w_bytes = int(layout["w13_w_off"]), int(layout["w13_w_bytes"])
    w13_s_off, w13_s_bytes = int(layout["w13_s_off"]), int(layout["w13_s_bytes"])
    w2_w_off, w2_w_bytes = int(layout["w2_w_off"]), int(layout["w2_w_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_b: torch.Tensor,
        top_w_f: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        w13 = _unpack_mxfp8_perm_i32(
            _extract_blob_i32_static(blobs, w13_w_off, w13_w_bytes),
            _extract_blob_i32_static(blobs, w13_s_off, w13_s_bytes),
            2 * I,
            D,
        )
        x_perm = _perm_byte4(x_b.to(torch.bfloat16))
        gu = torch.einsum("kid,d->ki", w13, x_perm).to(torch.float32)
        act = _situ_f32(gu[:, 0::2], gu[:, 1::2], situ_beta, situ_lb)
        w2 = _unpack_mxfp8_perm_i32(
            _extract_blob_i32_static(blobs, w2_w_off, w2_w_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            D,
            I,
        )
        a_perm = _perm_byte4(act.to(torch.bfloat16))
        dn = torch.einsum("kdi,ki->kd", w2, a_perm).to(torch.float32)
        return (top_w_f.to(torch.float32).unsqueeze(-1) * dn).sum(dim=0)

    return _fn


def eval_mxfp8_experts_decode_fast(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> torch.Tensor:
    """Compiled pure-int32 batched-K MXFP8 MoE decode (Inkling-2-Mini L20..23)."""
    if not isinstance(slot_ids, torch.Tensor):
        slot_ids = torch.tensor(list(slot_ids), dtype=torch.long, device=hbm_pool.device)
    D, I = int(layout["hidden_size"]), int(layout["inter_size"])
    key = f"mxfp8_dec_{D}_{I}_{situ_beta:.3g}_{situ_lb:.3g}"
    fn = _get_compiled(key, _make_mxfp8_decode_fn(layout, situ_beta, situ_lb), hbm_pool.device)
    return fn(hbm_pool, slot_ids, x_b, top_w_f)


def _make_mxfp8_ragged_block_fn(layout: dict, situ_beta: float, situ_lb: float, rdot: Callable) -> Callable:
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    w13_w_off, w13_w_bytes = int(layout["w13_w_off"]), int(layout["w13_w_bytes"])
    w13_s_off, w13_s_bytes = int(layout["w13_s_off"]), int(layout["w13_s_bytes"])
    w2_w_off, w2_w_bytes = int(layout["w2_w_off"]), int(layout["w2_w_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_sorted: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        x_perm = _perm_byte4(x_sorted)
        w13 = _unpack_mxfp8_perm_i32(
            _extract_blob_i32_static(blobs, w13_w_off, w13_w_bytes),
            _extract_blob_i32_static(blobs, w13_s_off, w13_s_bytes),
            2 * I,
            D,
        ).transpose(1, 2).contiguous()
        gu = rdot(x_perm, w13, group_sizes).to(torch.float32)
        act = _situ_f32(gu[:, 0::2], gu[:, 1::2], situ_beta, situ_lb)
        act_perm = _perm_byte4(act.to(torch.bfloat16))
        w2 = _unpack_mxfp8_perm_i32(
            _extract_blob_i32_static(blobs, w2_w_off, w2_w_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            D,
            I,
        ).transpose(1, 2).contiguous()
        return rdot(act_perm, w2, group_sizes).to(torch.float32)

    return _fn


def eval_mxfp8_moe_ragged(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> Optional[torch.Tensor]:
    """Grouped Tokamax `ragged_dot` MXFP8 MoE prefill on TPU v5e."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    rdot = get_ragged_dot_fn()
    if rdot is None:
        return None
    T, D = x_moe.shape
    I = int(layout["inter_size"])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    unique_items = list(by_slot.items())
    if not unique_items:
        return torch.zeros((T, D), dtype=torch.float32, device=dev)
    top_w_np = top_w.to(torch.float32).cpu().numpy()

    w13_bytes = 2 * I * D * 2
    max_g = max(1, (96 * 1024 * 1024) // max(1, w13_bytes))
    g_blk = 1
    for cand in (16, 8, 4, 2, 1):
        if cand <= max_g:
            g_blk = cand
            break

    key = f"mxfp8_rdot_{D}_{I}_{situ_beta:.3g}_{situ_lb:.3g}_{g_blk}"
    block_fn = _get_compiled(key, _make_mxfp8_ragged_block_fn(layout, situ_beta, situ_lb, rdot), dev)
    out = torch.zeros((T, D), dtype=torch.float32, device=dev)
    for c0 in range(0, len(unique_items), g_blk):
        chunk = unique_items[c0 : c0 + g_blk]
        sids = [sid for sid, _ in chunk]
        tok_list: List[int] = []
        w_list: List[float] = []
        gs_list: List[int] = []
        for _, pairs in chunk:
            gs_list.append(len(pairs))
            for t_i, k_i in pairs:
                tok_list.append(t_i)
                w_list.append(float(top_w_np[t_i, k_i]))
        while len(sids) < g_blk:
            sids.append(sids[0])
            gs_list.append(0)
        m_real = len(tok_list)
        m_pad = _bucket_m(m_real)
        if m_pad > m_real:
            pad_n = m_pad - m_real
            tok_list.extend([0] * pad_n)
            w_list.extend([0.0] * pad_n)
            gs_list[-1] += pad_n
        slot_t = torch.tensor(sids, dtype=torch.long, device=dev)
        tok_t = torch.tensor(tok_list, dtype=torch.long, device=dev)
        w_t = torch.tensor(w_list, dtype=torch.float32, device=dev)
        gs_t = torch.tensor(gs_list, dtype=torch.int32, device=dev)
        ye = block_fn(hbm_pool, slot_t, x_bf16.index_select(0, tok_t), gs_t)
        out.index_add_(0, tok_t, ye * w_t.unsqueeze(-1))
        del slot_t, tok_t, w_t, gs_t, ye
    if len(unique_items) > g_blk * 2:
        torch.accelerator.synchronize()
    return out


def _make_mxfp4_decode_fn(layout: dict, clamp_scale: float) -> Callable:
    I = int(layout["m1_rows"])
    L = int(layout["m1_cols"])
    w1_p_off, w1_p_bytes = int(layout["w1_p_off"]), int(layout["w1_p_bytes"])
    w1_s_off, w1_s_bytes = int(layout["w1_s_off"]), int(layout["w1_s_bytes"])
    w2_p_off, w2_p_bytes = int(layout["w2_p_off"]), int(layout["w2_p_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_b: torch.Tensor,
        top_w_f: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        w1 = _unpack_mxfp4_perm_i32(
            _extract_blob_i32_static(blobs, w1_p_off, w1_p_bytes),
            _extract_blob_i32_static(blobs, w1_s_off, w1_s_bytes),
            I,
            L,
        )
        x_perm = _perm_nibble8(x_b.to(torch.bfloat16))
        h1 = torch.einsum("kil,l->ki", w1, x_perm).to(torch.float32)
        act = _clamped_relu2_f32(h1, clamp_scale)
        w2 = _unpack_mxfp4_perm_i32(
            _extract_blob_i32_static(blobs, w2_p_off, w2_p_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            L,
            I,
        )
        a_perm = _perm_nibble8(act.to(torch.bfloat16))
        y = torch.einsum("kli,ki->kl", w2, a_perm).to(torch.float32)
        return (top_w_f.to(torch.float32).unsqueeze(-1) * y).sum(dim=0)

    return _fn


def eval_mxfp4_experts_decode_fast(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    clamp_scale: float = 16.0,
) -> torch.Tensor:
    """Compiled pure-int32 batched-K OCP MXFP4 MoE decode (Mistral 5 NemoChonk Nano)."""
    if not isinstance(slot_ids, torch.Tensor):
        slot_ids = torch.tensor(list(slot_ids), dtype=torch.long, device=hbm_pool.device)
    I, L = int(layout["m1_rows"]), int(layout["m1_cols"])
    key = f"mxfp4_dec_{I}_{L}_{clamp_scale:.3g}"
    fn = _get_compiled(key, _make_mxfp4_decode_fn(layout, clamp_scale), hbm_pool.device)
    return fn(hbm_pool, slot_ids, x_b, top_w_f)


def _make_mxfp4_ragged_block_fn(layout: dict, clamp_scale: float, rdot: Callable) -> Callable:
    I = int(layout["m1_rows"])
    L = int(layout["m1_cols"])
    w1_p_off, w1_p_bytes = int(layout["w1_p_off"]), int(layout["w1_p_bytes"])
    w1_s_off, w1_s_bytes = int(layout["w1_s_off"]), int(layout["w1_s_bytes"])
    w2_p_off, w2_p_bytes = int(layout["w2_p_off"]), int(layout["w2_p_bytes"])
    w2_s_off, w2_s_bytes = int(layout["w2_s_off"]), int(layout["w2_s_bytes"])

    def _fn(
        hbm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
        x_sorted: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        blobs = hbm_pool.index_select(0, slot_ids)
        x_perm = _perm_nibble8(x_sorted)
        w1 = _unpack_mxfp4_perm_i32(
            _extract_blob_i32_static(blobs, w1_p_off, w1_p_bytes),
            _extract_blob_i32_static(blobs, w1_s_off, w1_s_bytes),
            I,
            L,
        ).transpose(1, 2).contiguous()
        h1 = rdot(x_perm, w1, group_sizes).to(torch.float32)
        act = _clamped_relu2_f32(h1, clamp_scale)
        act_perm = _perm_nibble8(act.to(torch.bfloat16))
        w2 = _unpack_mxfp4_perm_i32(
            _extract_blob_i32_static(blobs, w2_p_off, w2_p_bytes),
            _extract_blob_i32_static(blobs, w2_s_off, w2_s_bytes),
            L,
            I,
        ).transpose(1, 2).contiguous()
        return rdot(act_perm, w2, group_sizes).to(torch.float32)

    return _fn


def eval_mxfp4_moe_ragged(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    clamp_scale: float = 16.0,
) -> Optional[torch.Tensor]:
    """Grouped Tokamax `ragged_dot` OCP MXFP4 MoE prefill on TPU v5e."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    rdot = get_ragged_dot_fn()
    if rdot is None:
        return None
    T, L = x_moe.shape
    I = int(layout["m1_rows"])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    unique_items = list(by_slot.items())
    if not unique_items:
        return torch.zeros((T, L), dtype=torch.float32, device=dev)
    top_w_np = top_w.to(torch.float32).cpu().numpy()

    w1_bytes = I * L * 2
    max_g = max(1, (32 * 1024 * 1024) // max(1, w1_bytes))
    g_blk = 1
    for cand in (16, 8, 4, 2, 1):
        if cand <= max_g:
            g_blk = cand
            break

    key = f"mxfp4_rdot_{I}_{L}_{clamp_scale:.3g}_{g_blk}"
    block_fn = _get_compiled(key, _make_mxfp4_ragged_block_fn(layout, clamp_scale, rdot), dev)
    out = torch.zeros((T, L), dtype=torch.float32, device=dev)
    for c0 in range(0, len(unique_items), g_blk):
        chunk = unique_items[c0 : c0 + g_blk]
        sids = [sid for sid, _ in chunk]
        tok_list: List[int] = []
        w_list: List[float] = []
        gs_list: List[int] = []
        for _, pairs in chunk:
            gs_list.append(len(pairs))
            for t_i, k_i in pairs:
                tok_list.append(t_i)
                w_list.append(float(top_w_np[t_i, k_i]))
        while len(sids) < g_blk:
            sids.append(sids[0])
            gs_list.append(0)
        m_real = len(tok_list)
        m_pad = _bucket_m(m_real)
        if m_pad > m_real:
            pad_n = m_pad - m_real
            tok_list.extend([0] * pad_n)
            w_list.extend([0.0] * pad_n)
            gs_list[-1] += pad_n
        slot_t = torch.tensor(sids, dtype=torch.long, device=dev)
        tok_t = torch.tensor(tok_list, dtype=torch.long, device=dev)
        w_t = torch.tensor(w_list, dtype=torch.float32, device=dev)
        gs_t = torch.tensor(gs_list, dtype=torch.int32, device=dev)
        ye = block_fn(hbm_pool, slot_t, x_bf16.index_select(0, tok_t), gs_t)
        out.index_add_(0, tok_t, ye * w_t.unsqueeze(-1))
        del slot_t, tok_t, w_t, gs_t, ye
        if len(unique_items) > g_blk * 4 and (((c0 // g_blk) + 1) % 8 == 0):
            torch.accelerator.synchronize()
    return out


# ---------------------------------------------------------------------------
# 13. Whole-block compiled Inkling-2-Mini kernels
# ---------------------------------------------------------------------------

def _make_inkling2_attn_pre_fn(
    n_head: int, n_kv: int, hd: int, d_rel: int, is_swa: bool,
    l2_thr: float, rel_l2_thr: float, eps: float, log_n_floor: int, log_alpha: float,
) -> Callable:
    inv_sqrt_hd = 1.0 / math.sqrt(hd)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    def _mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.to(torch.bfloat16), w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

    def _l2(x: torch.Tensor, sc: Optional[torch.Tensor], thr: float) -> torch.Tensor:
        v = x.to(torch.float32) * sc.to(torch.float32) if sc is not None else x.to(torch.float32)
        nrm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True)) + 1e-6
        return v * torch.clamp(thr / nrm, max=1.0)

    def _sconv(x: torch.Tensor, sw: torch.Tensor, hist: torch.Tensor, dyn: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        T, C = x.shape
        ext = torch.cat([hist.to(torch.float32), x.to(torch.float32)], dim=0)
        l3, l2, l1, l0 = ext[0:T], ext[1 : T + 1], ext[2 : T + 2], ext[3 : T + 3]
        acc = l3 * sw[:, 0] + l2 * sw[:, 1] + l1 * sw[:, 2] + l0 * sw[:, 3]
        if dyn is not None:
            dt = dyn.to(torch.float32).reshape(T, n_kv, 4)
            acc = acc + (
                l0.reshape(T, n_kv, hd) * dt[:, :, 0:1]
                + l1.reshape(T, n_kv, hd) * dt[:, :, 1:2]
                + l2.reshape(T, n_kv, hd) * dt[:, :, 2:3]
                + l3.reshape(T, n_kv, hd) * dt[:, :, 3:4]
            ).reshape(T, C)
            return (l0 + acc) * (1.0 / 3.0), ext
        return (l0 + acc) * inv_sqrt5, ext

    if is_swa:
        def _fn_swa(
            in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor,
            wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wr: torch.Tensor,
            sink_proj: torch.Tensor, gate_attn: torch.Tensor,
            k_sw: torch.Tensor, v_sw: torch.Tensor,
            k_hist: torch.Tensor, v_hist: torch.Tensor,
            q_sc: torch.Tensor, r_sc: torch.Tensor, rel_proj: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            T = in0.shape[0]
            q_raw = _mm(in0, wq).reshape(T, n_head, hd)
            k_raw = _mm(in1, wk)
            v_raw = _mm(in2, wv)
            rel_q_raw = _mm(in0, wr).reshape(T, n_head, d_rel)
            sinks = _mm(in0, sink_proj)
            gate_a = _mm(in0, gate_attn)

            k_sc, kh_ext = _sconv(k_raw, k_sw, k_hist, None)
            v_sc, vh_ext = _sconv(v_raw, v_sw, v_hist, None)

            q = _l2(q_raw, q_sc, l2_thr) * inv_sqrt_hd
            k = _l2(k_sc.reshape(T, n_kv, hd), None, l2_thr)
            vf = v_sc.reshape(T, n_kv, hd)
            v = vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps)
            rel_q = _l2(rel_q_raw, r_sc, rel_l2_thr)
            rel_base = torch.einsum("thd,dr->thr", rel_q.to(torch.bfloat16), rel_proj.to(torch.bfloat16)).to(torch.float32)
            rel_logits = torch.cat([rel_base, torch.zeros((T, n_head, 1), dtype=torch.float32, device=in0.device)], dim=-1)
            return q, k, v, rel_logits, sinks, gate_a, kh_ext, vh_ext

        return _fn_swa

    def _fn_global(
        in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor,
        wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wr: torch.Tensor,
        sink_proj: torch.Tensor, gate_attn: torch.Tensor,
        k_sw: torch.Tensor, v_sw: torch.Tensor,
        k_dyn_w: torch.Tensor, v_dyn_w: torch.Tensor,
        k_hist: torch.Tensor, v_hist: torch.Tensor,
        q_sc: torch.Tensor, r_sc: torch.Tensor, rel_proj: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = in0.shape[0]
        q_raw = _mm(in0, wq).reshape(T, n_head, hd)
        k_raw = _mm(in1, wk)
        v_raw = _mm(in2, wv)
        rel_q_raw = _mm(in0, wr).reshape(T, n_head, d_rel)
        sinks = _mm(in0, sink_proj)
        gate_a = _mm(in0, gate_attn)
        k_dyn = _mm(in1, k_dyn_w)
        v_dyn = _mm(in2, v_dyn_w)

        k_sc, kh_ext = _sconv(k_raw, k_sw, k_hist, k_dyn)
        v_sc, vh_ext = _sconv(v_raw, v_sw, v_hist, v_dyn)

        q = _l2(q_raw, q_sc, l2_thr)
        k = _l2(k_sc.reshape(T, n_kv, hd), None, l2_thr)
        vf = v_sc.reshape(T, n_kv, hd)
        v = vf * torch.rsqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + eps)
        rel_q = _l2(rel_q_raw, r_sc, rel_l2_thr)

        r = torch.clamp((positions.to(torch.float32) + 1.0) / float(log_n_floor), min=1.0)
        tau = 1.0 + log_alpha * torch.log(r)
        q = q * tau[:, None, None] * inv_sqrt_hd
        rel_q = rel_q * tau[:, None, None]
        rel_base = torch.einsum("thd,dr->thr", rel_q.to(torch.bfloat16), rel_proj.to(torch.bfloat16)).to(torch.float32)
        rel_logits = torch.cat([rel_base, torch.zeros((T, n_head, 1), dtype=torch.float32, device=in0.device)], dim=-1)
        return q, k, v, rel_logits, sinks, gate_a, kh_ext, vh_ext

    return _fn_global


def inkling2_attn_pre_fast(
    layer: Any, in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor,
    k_hist: torch.Tensor, v_hist: torch.Tensor, positions: torch.Tensor, cfg: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_head, n_kv, hd, d_rel = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel
    q_sc = layer.q_l2_scale.reshape(1, -1, hd) if layer.q_l2_scale.numel() == n_head * hd else layer.q_l2_scale.reshape(1, 1, hd)
    r_sc = layer.rel_l2_scale.reshape(1, -1, d_rel) if layer.rel_l2_scale.numel() == n_head * d_rel else layer.rel_l2_scale.reshape(1, 1, d_rel)
    key = f"ink2_apre_{n_head}_{n_kv}_{hd}_{d_rel}_{int(layer.is_swa)}"
    fn = _get_compiled(
        key,
        _make_inkling2_attn_pre_fn(
            n_head, n_kv, hd, d_rel, layer.is_swa,
            cfg.l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps,
            cfg.log_pos_n_floor, cfg.log_pos_alpha,
        ),
        in0.device,
    )
    if layer.is_swa:
        return fn(
            in0, in1, in2,
            layer.wq, layer.wk, layer.wv, layer.wr, layer.attn_sink_proj, layer.gate_attn,
            layer.k_sconv_static, layer.v_sconv_static, k_hist, v_hist,
            q_sc, r_sc, layer.rel_logits_proj,
        )
    return fn(
        in0, in1, in2,
        layer.wq, layer.wk, layer.wv, layer.wr, layer.attn_sink_proj, layer.gate_attn,
        layer.k_sconv_static, layer.v_sconv_static, layer.k_sconv_proj, layer.v_sconv_proj,
        k_hist, v_hist, q_sc, r_sc, layer.rel_logits_proj, positions,
    )


def _make_inkling2_attn_post_fn(n_head: int, n_kv: int, hd: int, rel_ext: int, is_swa: bool) -> Callable:
    n_rep = n_head // n_kv
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    def _fn(
        q_scaled: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        rel_logits: torch.Tensor,
        sinks: torch.Tensor,
        gate_a: torch.Tensor,
        positions: torch.Tensor,
        slot_ids: torch.Tensor,
        wo: torch.Tensor,
        attn_sconv: torch.Tensor,
        attn_hist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = q_scaled.shape[0]
        cap = k_cache.shape[0]
        if is_swa:
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            valid = (key_pos >= 0) & (dist < cap)
        else:
            dist = positions.unsqueeze(1) - slot_ids.unsqueeze(0)
            valid = dist >= 0
        rel_idx = torch.clamp(dist, 0, rel_ext)

        q_g = q_scaled.reshape(T, n_kv, n_rep, hd).to(torch.bfloat16)
        scores = torch.einsum("tgrd,sgd->tgrs", q_g, k_cache.to(torch.bfloat16)).to(torch.float32).reshape(T, n_head, cap)
        rel_bias = torch.gather(rel_logits, 2, rel_idx.unsqueeze(1).expand(T, n_head, cap))
        scores = torch.where(valid.unsqueeze(1), scores + rel_bias, torch.full_like(scores, -1e30))
        probs = torch.softmax(torch.cat([scores, sinks.unsqueeze(-1)], dim=-1), dim=-1)[..., :-1]
        attn_out = torch.einsum(
            "tgrs,sgd->tgrd", probs.reshape(T, n_kv, n_rep, cap).to(torch.bfloat16), v_cache.to(torch.bfloat16)
        ).to(torch.float32).reshape(T, n_head * hd)

        gated = (attn_out * torch.sigmoid(gate_a)).to(torch.bfloat16)
        o_proj = torch.matmul(gated, wo.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

        ext = torch.cat([attn_hist.to(torch.float32), o_proj], dim=0)
        acc = (
            ext[0:T] * attn_sconv[:, 0]
            + ext[1 : T + 1] * attn_sconv[:, 1]
            + ext[2 : T + 2] * attn_sconv[:, 2]
            + ext[3 : T + 3] * attn_sconv[:, 3]
        )
        return (ext[3 : T + 3] + acc) * inv_sqrt5, ext

    return _fn


def inkling2_attn_post_fast(
    q_scaled: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    rel_logits: torch.Tensor, sinks: torch.Tensor, gate_a: torch.Tensor,
    positions: torch.Tensor, slot_ids: torch.Tensor, layer: Any,
    attn_hist: torch.Tensor, cfg: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = f"ink2_apost_{cfg.num_attention_heads}_{cfg.num_key_value_heads}_{cfg.head_dim}_{int(layer.is_swa)}_{k_cache.shape[0]}"
    fn = _get_compiled(
        key,
        _make_inkling2_attn_post_fn(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, layer.is_swa),
        q_scaled.device,
    )
    return fn(q_scaled, k_cache, v_cache, rel_logits, sinks, gate_a, positions, slot_ids, layer.wo, layer.attn_sconv, attn_hist)


def _make_inkling2_router_fn(top_k: int, routed_scale: float, eps: float) -> Callable:
    def _fn(
        mlp_in: torch.Tensor, mlp_norm: torch.Tensor, router_w: torch.Tensor, router_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = mlp_in.to(torch.float32)
        h = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * mlp_norm.to(torch.float32)
        r_logits = torch.matmul(h.to(torch.bfloat16), router_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        probs = torch.sigmoid(r_logits)
        scores = probs + router_b.to(torch.float32).unsqueeze(0)
        _, top_idx = torch.topk(scores, top_k, dim=-1)
        top_p = torch.gather(probs, -1, top_idx)
        top_w = top_p * (routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
        return h, top_idx, top_w

    return _fn


def inkling2_router_fast(
    mlp_in: torch.Tensor, layer: Any, *, top_k: int, routed_scale: float, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"ink2_rtr_{top_k}_{routed_scale:.3g}_{eps:.2g}"
    fn = _get_compiled(key, _make_inkling2_router_fn(top_k, routed_scale, eps), mlp_in.device)
    return fn(mlp_in, layer.mlp_norm, layer.router_w, layer.router_b)


def _make_inkling2_mlp_post_fn() -> Callable:
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    def _fn(
        residual: torch.Tensor, moe_out: torch.Tensor, mlp_sconv: torch.Tensor, mlp_hist: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = moe_out.shape[0]
        ext = torch.cat([mlp_hist.to(torch.float32), moe_out.to(torch.float32)], dim=0)
        acc = (
            ext[0:T] * mlp_sconv[:, 0]
            + ext[1 : T + 1] * mlp_sconv[:, 1]
            + ext[2 : T + 2] * mlp_sconv[:, 2]
            + ext[3 : T + 3] * mlp_sconv[:, 3]
        )
        return residual.to(torch.float32) + (ext[3 : T + 3] + acc) * inv_sqrt5, ext

    return _fn


def inkling2_mlp_post_fast(
    residual: torch.Tensor, moe_out: torch.Tensor, mlp_sconv: torch.Tensor, mlp_hist: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    fn = _get_compiled("ink2_mpost", _make_inkling2_mlp_post_fn(), residual.device)
    return fn(residual, moe_out, mlp_sconv, mlp_hist)


def _make_inkling2_loop_ctrl_fn(eps: float) -> Callable:
    def _fn(
        cur: torch.Tensor, msg: torch.Tensor,
        w_down: torch.Tensor, w_gain: torch.Tensor, w_forget: torch.Tensor,
    ) -> torch.Tensor:
        cf, mf = cur.to(torch.float32), msg.to(torch.float32)
        cn = cf * torch.rsqrt(torch.mean(cf * cf, dim=-1, keepdim=True) + eps)
        mn = mf * torch.rsqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + eps)
        cat_b = torch.cat([cn, mn], dim=-1).to(torch.bfloat16)
        gate = torch.matmul(cat_b, w_down.to(torch.bfloat16).transpose(-1, -2))
        g = torch.tanh(torch.matmul(gate, w_gain.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32))
        f = torch.tanh(torch.matmul(gate, w_forget.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32))
        return (1.0 - f) * cf + g * mf

    return _fn


def inkling2_loop_ctrl_fast(
    cur: torch.Tensor, msg: torch.Tensor, ctrl: Any, eps: float
) -> torch.Tensor:
    key = f"ink2_lctrl_{eps:.2g}"
    fn = _get_compiled(key, _make_inkling2_loop_ctrl_fn(eps), cur.device)
    return fn(cur, msg, ctrl.down_weight, ctrl.gain_weight, ctrl.forget_weight)


def _make_inkling2_attn_res_mix_fn(eps: float, squeeze_q: bool) -> Callable:
    def _fn(all_states: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        sf = all_states.to(torch.float32)  # [S, T, D]
        normed = sf * torch.rsqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
        D = sf.shape[-1]
        normed_t = normed.permute(1, 0, 2)  # [T, S, D]
        scores = (normed_t.unsqueeze(1) * q2.to(torch.float32).unsqueeze(0).unsqueeze(2)).sum(dim=-1) / math.sqrt(D)
        weights = torch.softmax(scores, dim=-1)
        out = (weights.unsqueeze(-1) * normed_t.unsqueeze(1)).sum(dim=2)
        return out[:, 0, :] if squeeze_q else out

    return _fn


def inkling2_attn_res_mix_fast(
    blocks: Sequence[torch.Tensor], cur: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    squeeze_q = queries.ndim == 1
    q2 = queries.unsqueeze(0) if squeeze_q else queries
    all_states = torch.stack([*blocks, cur], dim=0)
    key = f"ink2_armix_{all_states.shape[0]}_{q2.shape[0]}_{int(squeeze_q)}"
    fn = _get_compiled(key, _make_inkling2_attn_res_mix_fn(eps, squeeze_q), cur.device)
    return fn(all_states, q2)


def _make_rmsnorm_fast_fn(eps: float) -> Callable:
    def _fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)

    return _fn


def rmsnorm_fast(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    fn = _get_compiled(f"rmsn_{eps:.2g}", _make_rmsnorm_fast_fn(eps), x.device)
    return fn(x, w)


def _make_bf16_linear_chunk_fn() -> Callable:
    def _fn(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.to(torch.bfloat16), w_bf16.transpose(-1, -2)).to(torch.float32)
    return _fn


def bf16_linear_chunked_fast(x: torch.Tensor, w_bf16: torch.Tensor, out_limit: Optional[int] = None) -> torch.Tensor:
    """Compiled chunked BF16 linear layer (used for Inkling-2-Mini 200k unembed)."""
    out_dim = int(w_bf16.shape[0]) if out_limit is None else min(int(w_bf16.shape[0]), out_limit)
    in_dim = int(w_bf16.shape[1])
    parts = []
    for r0 in range(0, out_dim, 32768):
        r1 = min(out_dim, r0 + 32768)
        fn = _get_compiled(f"bf16_lin_{r1 - r0}_{in_dim}", _make_bf16_linear_chunk_fn(), x.device)
        parts.append(fn(x, w_bf16[r0:r1].contiguous()))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# 13b. Mosaic TPU Pallas VMEM-fused Col-Major NVFP4/MXFP8 & Whole-Visit Inkling-2-Mini
# ---------------------------------------------------------------------------

_PALLAS_INK2_CACHE: Dict[str, Any] = {}
_INK2_PALLAS_BUCKETS = (16, 32, 64, 128, 256, 512)


def _bucket_ink2_bins(n: int) -> int:
    for b in _INK2_PALLAS_BUCKETS:
        if n <= b:
            return b
    return ((n + 63) // 64) * 64


def _get_inkling2_pallas_ops(layout: dict, kind: str, situ_beta: float, situ_lb: float) -> Optional[Dict[str, Any]]:
    """Build & cache Mosaic TPU Pallas VMEM-fused col-major NVFP4/MXFP8 ops via `torch.tpu.pallas.jax_op`."""
    if not layout.get("colmajor", False):
        return None
    D = int(layout["hidden_size"])
    I = int(layout["inter_size"])
    key = f"{kind}_{D}_{I}_{situ_beta:.4g}_{situ_lb:.4g}"
    if key in _PALLAS_INK2_CACHE:
        return _PALLAS_INK2_CACHE[key]
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        jax_op = torch.tpu.pallas.jax_op
    except Exception:
        _PALLAS_INK2_CACHE[key] = None
        return None

    tile_r = 256 if (D % 256 == 0) else 128
    inv_sqrt5 = 1.0 / math.sqrt(5.0)
    beta_f = float(situ_beta)
    lb_f = float(situ_lb)
    tag = f"{kind}_{D}_{I}_{int(round(beta_f * 100))}_{int(round(lb_f * 100))}"

    def _e2m1_p(n):
        sign_bits = (n & 8) << 28
        mag = n & 7
        norm_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
        mag_bits = jnp.where(mag < 2, mag * 0x3F000000, norm_bits)
        return jax.lax.bitcast_convert_type(sign_bits | mag_bits, jnp.float32).astype(jnp.bfloat16)

    def _e4m3_p(b):
        sign_bit = (b & 0x80) << 24
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        norm = jax.lax.bitcast_convert_type(sign_bit | ((exp + 120) << 23) | (mant << 20), jnp.float32)
        sub = mant.astype(jnp.float32) * (1.0 / 512.0)
        sub = jnp.where((b & 0x80) != 0, -sub, sub)
        val = jnp.where(exp == 0, sub, norm)
        val = jnp.where((b & 0x7F) == 0x7F, 0.0, val)
        return val.astype(jnp.bfloat16)

    def _ue8m0_p(e):
        valid = (e > 0) & (e < 255)
        return jax.lax.bitcast_convert_type(jnp.where(valid, e << 23, 0), jnp.float32).astype(jnp.bfloat16)

    def _situ_p(g, u):
        return ((beta_f * jnp.tanh(g / beta_f) * jax.nn.sigmoid(g)) * (lb_f * jnp.tanh(u / lb_f))).astype(jnp.bfloat16)

    if kind == "nvfp4":
        w13_p_r0 = int(layout["w13_p_r0"])
        w13_p_nr = int(layout["w13_p_nr"])
        w13_s_r0 = int(layout["w13_s_r0"])
        w13_s_real = int(layout["w13_s_real"])
        w2_p_r0 = int(layout["w2_p_r0"])
        w2_p_nr = int(layout["w2_p_nr"])
        w2_s_r0 = int(layout["w2_s_r0"])
        w2_s_real = int(layout["w2_s_real"])

        def _pallas_nvfp4_mm(pool, idx, x_blk, p_r0, c8, s_r0, c64, hdr_row, rows, cols):
            P = idx.shape[0]
            B = x_blk.shape[-2]
            is_shared = (x_blk.ndim == 2)
            x_spec = (
                pl.BlockSpec((B, cols), lambda p, rt, idx_r: (0, 0))
                if is_shared
                else pl.BlockSpec((None, B, cols), lambda p, rt, idx_r: (p, 0, 0))
            )
            n_tiles = rows // tile_r
            tot_r = pool.shape[1]

            def _kernel(idx_ref, blk_ref, x_ref, out_ref):
                blk = blk_ref[...]
                outer = jax.lax.bitcast_convert_type(blk[hdr_row, 0], jnp.float32).astype(jnp.bfloat16)
                p = blk[p_r0 : p_r0 + c8, :]
                s = blk[s_r0 : s_r0 + c64, :]
                s_bytes = [_e4m3_p((s >> (8 * j)) & 0xFF) * outer for j in range(4)]
                s_rep = jnp.stack(
                    [s_bytes[0], s_bytes[0], s_bytes[1], s_bytes[1], s_bytes[2], s_bytes[2], s_bytes[3], s_bytes[3]],
                    axis=1,
                ).reshape(c8, tile_r)
                w_full = jnp.concatenate([_e2m1_p((p >> (4 * b)) & 0xF) * s_rep for b in range(8)], axis=0)
                out_ref[...] = jax.lax.dot_general(
                    x_ref[...], w_full,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            return pl.pallas_call(
                _kernel,
                out_shape=jax.ShapeDtypeStruct((P, B, rows), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(P, n_tiles),
                    in_specs=[
                        pl.BlockSpec((None, tot_r, tile_r), lambda p, rt, idx_r: (idx_r[p], 0, rt)),
                        x_spec,
                    ],
                    out_specs=pl.BlockSpec((None, B, tile_r), lambda p, rt, idx_r: (p, 0, rt)),
                ),
            )(idx, pool, x_blk)

        def _dec_impl(p: jax.Array, idx: jax.Array, x_f32: jax.Array, tw: jax.Array) -> jax.Array:
            xb = x_f32.astype(jnp.bfloat16)
            xp = jnp.concatenate([xb[b::8] for b in range(8)], axis=-1)
            x_pad = jnp.zeros((8, D), dtype=jnp.bfloat16).at[0, :].set(xp)
            gu = _pallas_nvfp4_mm(p, idx, x_pad, w13_p_r0, w13_p_nr, w13_s_r0, w13_s_real, 0, 2 * I, D)[:, 0, :]
            act = _situ_p(gu[:, 0::2], gu[:, 1::2])
            ap = jnp.concatenate([act[:, b::8] for b in range(8)], axis=-1)
            a_pad = jnp.zeros((idx.shape[0], 8, I), dtype=jnp.bfloat16).at[:, 0, :].set(ap)
            dn = _pallas_nvfp4_mm(p, idx, a_pad, w2_p_r0, w2_p_nr, w2_s_r0, w2_s_real, 1, D, I)[:, 0, :]
            return jnp.sum(tw[:, None] * dn, axis=0)

        def _dec_post_impl(
            p: jax.Array, idx: jax.Array, x_f32: jax.Array, tw: jax.Array,
            residual: jax.Array, mlp_sconv: jax.Array, mlp_hist: jax.Array,
        ) -> Tuple[jax.Array, jax.Array]:
            moe_1d = _dec_impl(p, idx, x_f32, tw)
            moe_2d = moe_1d[None, :]
            ext = jnp.concatenate([mlp_hist.astype(jnp.float32), moe_2d], axis=0)
            acc = (
                ext[0:1] * mlp_sconv[:, 0]
                + ext[1:2] * mlp_sconv[:, 1]
                + ext[2:3] * mlp_sconv[:, 2]
                + ext[3:4] * mlp_sconv[:, 3]
            )
            cur_out = residual.astype(jnp.float32) + (ext[3:4] + acc) * inv_sqrt5
            return cur_out, ext[1:4]

        def _pf_impl(p: jax.Array, idx: jax.Array, x_bins: jax.Array) -> jax.Array:
            xp = jnp.concatenate([x_bins[:, :, b::8] for b in range(8)], axis=-1)
            gu = _pallas_nvfp4_mm(p, idx, xp, w13_p_r0, w13_p_nr, w13_s_r0, w13_s_real, 0, 2 * I, D)
            act = _situ_p(gu[:, :, 0::2], gu[:, :, 1::2])
            ap = jnp.concatenate([act[:, :, b::8] for b in range(8)], axis=-1)
            return _pallas_nvfp4_mm(p, idx, ap, w2_p_r0, w2_p_nr, w2_s_r0, w2_s_real, 1, D, I)

        _dec_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_f32": jax.Array, "tw": jax.Array, "return": jax.Array,
        }
        _dec_post_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_f32": jax.Array, "tw": jax.Array,
            "residual": jax.Array, "mlp_sconv": jax.Array, "mlp_hist": jax.Array,
            "return": Tuple[jax.Array, jax.Array],
        }
        _pf_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_bins": jax.Array, "return": jax.Array,
        }
        ops = {
            "dec": jax_op(f"siphon::ink2_dec_{tag}", _dec_impl),
            "dec_post": jax_op(f"siphon::ink2_decpost_{tag}", _dec_post_impl),
            "pf": jax_op(f"siphon::ink2_pf_{tag}", _pf_impl),
        }
    else:
        w13_w_r0 = int(layout["w13_w_r0"])
        w13_w_nr = int(layout["w13_w_nr"])
        w13_s_r0 = int(layout["w13_s_r0"])
        w13_s_real = int(layout["w13_s_real"])
        w2_w_r0 = int(layout["w2_w_r0"])
        w2_w_nr = int(layout["w2_w_nr"])
        w2_s_r0 = int(layout["w2_s_r0"])
        w2_s_real = int(layout["w2_s_real"])

        def _pallas_mxfp8_mm(pool, idx, x_blk, w_r0, c4, s_r0, c128, rows, cols):
            P = idx.shape[0]
            B = x_blk.shape[-2]
            is_shared = (x_blk.ndim == 2)
            x_spec = (
                pl.BlockSpec((B, cols), lambda p, rt, idx_r: (0, 0))
                if is_shared
                else pl.BlockSpec((None, B, cols), lambda p, rt, idx_r: (p, 0, 0))
            )
            n_tiles = rows // tile_r
            tot_r = pool.shape[1]

            def _kernel(idx_ref, blk_ref, x_ref, out_ref):
                blk = blk_ref[...]
                w = blk[w_r0 : w_r0 + c4, :]
                s = blk[s_r0 : s_r0 + c128, :]
                s_bytes = [_ue8m0_p((s >> (8 * j)) & 0xFF) for j in range(4)]
                s_rep = jnp.stack([s_bytes[j] for j in range(4) for _ in range(8)], axis=1).reshape(c4, tile_r)
                w_full = jnp.concatenate([_e4m3_p((w >> (8 * j)) & 0xFF) * s_rep for j in range(4)], axis=0)
                out_ref[...] = jax.lax.dot_general(
                    x_ref[...], w_full,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            return pl.pallas_call(
                _kernel,
                out_shape=jax.ShapeDtypeStruct((P, B, rows), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(P, n_tiles),
                    in_specs=[
                        pl.BlockSpec((None, tot_r, tile_r), lambda p, rt, idx_r: (idx_r[p], 0, rt)),
                        x_spec,
                    ],
                    out_specs=pl.BlockSpec((None, B, tile_r), lambda p, rt, idx_r: (p, 0, rt)),
                ),
            )(idx, pool, x_blk)

        def _dec_impl(p: jax.Array, idx: jax.Array, x_f32: jax.Array, tw: jax.Array) -> jax.Array:
            xb = x_f32.astype(jnp.bfloat16)
            xp = jnp.concatenate([xb[j::4] for j in range(4)], axis=-1)
            x_pad = jnp.zeros((8, D), dtype=jnp.bfloat16).at[0, :].set(xp)
            gu = _pallas_mxfp8_mm(p, idx, x_pad, w13_w_r0, w13_w_nr, w13_s_r0, w13_s_real, 2 * I, D)[:, 0, :]
            act = _situ_p(gu[:, 0::2], gu[:, 1::2])
            ap = jnp.concatenate([act[:, j::4] for j in range(4)], axis=-1)
            a_pad = jnp.zeros((idx.shape[0], 8, I), dtype=jnp.bfloat16).at[:, 0, :].set(ap)
            dn = _pallas_mxfp8_mm(p, idx, a_pad, w2_w_r0, w2_w_nr, w2_s_r0, w2_s_real, D, I)[:, 0, :]
            return jnp.sum(tw[:, None] * dn, axis=0)

        def _dec_post_impl(
            p: jax.Array, idx: jax.Array, x_f32: jax.Array, tw: jax.Array,
            residual: jax.Array, mlp_sconv: jax.Array, mlp_hist: jax.Array,
        ) -> Tuple[jax.Array, jax.Array]:
            moe_1d = _dec_impl(p, idx, x_f32, tw)
            moe_2d = moe_1d[None, :]
            ext = jnp.concatenate([mlp_hist.astype(jnp.float32), moe_2d], axis=0)
            acc = (
                ext[0:1] * mlp_sconv[:, 0]
                + ext[1:2] * mlp_sconv[:, 1]
                + ext[2:3] * mlp_sconv[:, 2]
                + ext[3:4] * mlp_sconv[:, 3]
            )
            cur_out = residual.astype(jnp.float32) + (ext[3:4] + acc) * inv_sqrt5
            return cur_out, ext[1:4]

        def _pf_impl(p: jax.Array, idx: jax.Array, x_bins: jax.Array) -> jax.Array:
            xp = jnp.concatenate([x_bins[:, :, j::4] for j in range(4)], axis=-1)
            gu = _pallas_mxfp8_mm(p, idx, xp, w13_w_r0, w13_w_nr, w13_s_r0, w13_s_real, 2 * I, D)
            act = _situ_p(gu[:, :, 0::2], gu[:, :, 1::2])
            ap = jnp.concatenate([act[:, :, j::4] for j in range(4)], axis=-1)
            return _pallas_mxfp8_mm(p, idx, ap, w2_w_r0, w2_w_nr, w2_s_r0, w2_s_real, D, I)

        _dec_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_f32": jax.Array, "tw": jax.Array, "return": jax.Array,
        }
        _dec_post_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_f32": jax.Array, "tw": jax.Array,
            "residual": jax.Array, "mlp_sconv": jax.Array, "mlp_hist": jax.Array,
            "return": Tuple[jax.Array, jax.Array],
        }
        _pf_impl.__annotations__ = {
            "p": jax.Array, "idx": jax.Array, "x_bins": jax.Array, "return": jax.Array,
        }
        ops = {
            "dec": jax_op(f"siphon::ink2_dec_{tag}", _dec_impl),
            "dec_post": jax_op(f"siphon::ink2_decpost_{tag}", _dec_post_impl),
            "pf": jax_op(f"siphon::ink2_pf_{tag}", _pf_impl),
        }

    _PALLAS_INK2_CACHE[key] = ops
    return ops


def eval_inkling2_colmajor_decode_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    kind: str,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> Optional[torch.Tensor]:
    """Mosaic TPU Pallas VMEM-fused col-major NVFP4/MXFP8 decode (~0.31 ms / 8 experts)."""
    if hbm_pool.device.type != "tpu":
        return None
    ops = _get_inkling2_pallas_ops(layout, kind, situ_beta, situ_lb)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=hbm_pool.device)
    )
    return ops["dec"](hbm_pool, idx_t, x_b.to(torch.float32), top_w_f.to(torch.float32))


def eval_inkling2_colmajor_decode_and_post_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    residual: torch.Tensor,
    mlp_sconv: torch.Tensor,
    mlp_hist: torch.Tensor,
    layout: dict,
    kind: str,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused Pallas VMEM NVFP4/MXFP8 decode + mlp ShortConv-4 + residual (~0.31 ms total)."""
    if hbm_pool.device.type != "tpu":
        return None
    ops = _get_inkling2_pallas_ops(layout, kind, situ_beta, situ_lb)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=hbm_pool.device)
    )
    return ops["dec_post"](
        hbm_pool, idx_t,
        x_b if x_b.dtype == torch.float32 else x_b.to(torch.float32),
        top_w_f if top_w_f.dtype == torch.float32 else top_w_f.to(torch.float32),
        residual if residual.dtype == torch.float32 else residual.to(torch.float32),
        mlp_sconv if mlp_sconv.dtype == torch.float32 else mlp_sconv.to(torch.float32),
        mlp_hist if mlp_hist.dtype == torch.float32 else mlp_hist.to(torch.float32),
    )


def eval_inkling2_colmajor_prefill_pallas(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    kind: str,
    situ_beta: float = 4.0,
    situ_lb: float = 25.0,
) -> Optional[torch.Tensor]:
    """Batched 8-token-bin Mosaic TPU Pallas VMEM-fused NVFP4/MXFP8 prefill (~3.4 ms / 64-tok layer)."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    ops = _get_inkling2_pallas_ops(layout, kind, situ_beta, situ_lb)
    if ops is None:
        return None
    T, D = int(x_moe.shape[0]), int(x_moe.shape[1])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    if not by_slot:
        return torch.zeros((T, D), dtype=torch.float32, device=dev)

    top_w_np = top_w.to(torch.float32).cpu().numpy()
    B = 8
    bin_sids: List[int] = []
    bin_toks: List[int] = []
    bin_ws: List[float] = []
    for sid, pairs in by_slot.items():
        for i0 in range(0, len(pairs), B):
            sub = pairs[i0 : i0 + B]
            bin_sids.append(sid)
            for t_i, k_i in sub:
                bin_toks.append(t_i)
                bin_ws.append(float(top_w_np[t_i, k_i]))
            if len(sub) < B:
                pad_n = B - len(sub)
                bin_toks.extend([0] * pad_n)
                bin_ws.extend([0.0] * pad_n)

    P_real = len(bin_sids)
    P_pad = _bucket_ink2_bins(P_real)
    if P_pad > P_real:
        pad_b = P_pad - P_real
        bin_sids.extend([bin_sids[0]] * pad_b)
        bin_toks.extend([0] * (pad_b * B))
        bin_ws.extend([0.0] * (pad_b * B))

    sids_t = torch.tensor(bin_sids, dtype=torch.int32, device=dev)
    toks_t = torch.tensor(bin_toks, dtype=torch.long, device=dev)
    ws_t = torch.tensor(bin_ws, dtype=torch.float32, device=dev)
    x_bins = x_bf16.index_select(0, toks_t).reshape(P_pad, B, D)
    ye_bins = ops["pf"](hbm_pool, sids_t, x_bins)  # [P_pad, B, D] f32
    out = torch.zeros((T, D), dtype=torch.float32, device=dev)
    out.index_add_(0, toks_t, ye_bins.reshape(P_pad * B, D) * ws_t.unsqueeze(-1))
    return out


_INK2_BLK_MASKS: Dict[Tuple[str, int], torch.Tensor] = {}


def _get_ink2_blk_mask(dev: torch.device, n_blk: int) -> torch.Tensor:
    k = (str(dev), n_blk)
    m = _INK2_BLK_MASKS.get(k)
    if m is None:
        m = torch.tensor([i < n_blk for i in range(4)], dtype=torch.bool, device=dev)
        _INK2_BLK_MASKS[k] = m
    return m


def _make_inkling2_visit_attn_to_router_fn(
    n_head: int, n_kv: int, hd: int, d_rel: int, rel_ext: int,
    is_swa: bool, has_prev: bool, has_msgs: bool, is_blk_bnd: bool, is_decode: bool,
    l2_thr: float, rel_l2_thr: float, eps: float, log_n_floor: int, log_alpha: float,
    top_k: int, routed_scale: float,
) -> Callable:
    n_rep = n_head // n_kv
    inv_sqrt_hd = 1.0 / math.sqrt(hd)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    def _mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.to(torch.bfloat16), w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

    def _rms(x: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
        xf = x.to(torch.float32)
        y = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        return y * w.to(torch.float32) if w is not None else y

    def _l2(x: torch.Tensor, sc: Optional[torch.Tensor], thr: float) -> torch.Tensor:
        v = x.to(torch.float32) * sc.to(torch.float32) if sc is not None else x.to(torch.float32)
        nrm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True)) + 1e-6
        return v * torch.clamp(thr / nrm, max=1.0)

    def _ctrl(cur_x: torch.Tensor, msg_x: torch.Tensor, wd: torch.Tensor, wg: torch.Tensor, wf: torch.Tensor) -> torch.Tensor:
        cf, mf = cur_x.to(torch.float32), msg_x.to(torch.float32)
        cat_b = torch.cat([_rms(cf), _rms(mf)], dim=-1).to(torch.bfloat16)
        gate = torch.matmul(cat_b, wd.to(torch.bfloat16).transpose(-1, -2))
        g = torch.tanh(torch.matmul(gate, wg.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32))
        f = torch.tanh(torch.matmul(gate, wf.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32))
        return (1.0 - f) * cf + g * mf

    def _mix_masked(all_n: torch.Tensor, vmask: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        # all_n: [S, T, D] already RMS-normalized; vmask: [S] bool; q2: [Q, D]
        D = all_n.shape[-1]
        nt = all_n.permute(1, 0, 2)  # [T, S, D]
        sc = (nt.unsqueeze(1) * q2.to(torch.float32).unsqueeze(0).unsqueeze(2)).sum(dim=-1) / math.sqrt(D)  # [T, Q, S]
        sc = torch.where(vmask.unsqueeze(0).unsqueeze(0), sc, torch.full_like(sc, -1e30))
        w = torch.softmax(sc, dim=-1)
        return (w.unsqueeze(-1) * nt.unsqueeze(1)).sum(dim=2)  # [T, Q, D]

    def _sconv(x: torch.Tensor, sw: torch.Tensor, hist: torch.Tensor, dyn: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        T, C = x.shape
        ext = torch.cat([hist.to(torch.float32), x.to(torch.float32)], dim=0)
        l3, l2, l1, l0 = ext[0:T], ext[1 : T + 1], ext[2 : T + 2], ext[3 : T + 3]
        acc = l3 * sw[:, 0] + l2 * sw[:, 1] + l1 * sw[:, 2] + l0 * sw[:, 3]
        if dyn is not None:
            dt = dyn.to(torch.float32).reshape(T, n_kv, 4)
            acc = acc + (
                l0.reshape(T, n_kv, hd) * dt[:, :, 0:1]
                + l1.reshape(T, n_kv, hd) * dt[:, :, 1:2]
                + l2.reshape(T, n_kv, hd) * dt[:, :, 2:3]
                + l3.reshape(T, n_kv, hd) * dt[:, :, 3:4]
            ).reshape(T, C)
            return (l0 + acc) * (1.0 / 3.0), ext
        return (l0 + acc) * inv_sqrt5, ext

    def _fn(
        cur: torch.Tensor,
        blocks_n: torch.Tensor,       # [4, T, D]
        blk_mask: torch.Tensor,       # [4] bool
        attn_q: torch.Tensor,         # [Q_a, D] (unused if not has_prev)
        mlp_q: torch.Tensor,          # [1, D]
        bank_all_n: torch.Tensor,     # [2, T, D] (unused if not has_msgs)
        cp_msg_q: torch.Tensor,       # [4, D] (unused if not has_msgs)
        c_attn_d: torch.Tensor, c_attn_g: torch.Tensor, c_attn_f: torch.Tensor,
        c_k_d: torch.Tensor, c_k_g: torch.Tensor, c_k_f: torch.Tensor,
        c_v_d: torch.Tensor, c_v_g: torch.Tensor, c_v_f: torch.Tensor,
        c_mlp_d: torch.Tensor, c_mlp_g: torch.Tensor, c_mlp_f: torch.Tensor,
        n0_w: torch.Tensor, n1_w: torch.Tensor, n2_w: torch.Tensor,
        wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wo: torch.Tensor,
        wr: torch.Tensor, sink_proj: torch.Tensor, gate_attn: torch.Tensor,
        k_sw: torch.Tensor, v_sw: torch.Tensor, attn_sconv: torch.Tensor,
        k_dyn_w: torch.Tensor, v_dyn_w: torch.Tensor,
        q_sc: torch.Tensor, r_sc: torch.Tensor, rel_proj: torch.Tensor,
        k_hist: torch.Tensor, v_hist: torch.Tensor, attn_hist: torch.Tensor,
        k_cache: torch.Tensor, v_cache: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        mlp_norm: torch.Tensor, router_w: torch.Tensor, router_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = cur.shape[0]
        dev = cur.device
        residual = cur.to(torch.float32)
        cur_n = _rms(residual)

        if has_prev:
            all_n_a = torch.cat([blocks_n, cur_n.unsqueeze(0)], dim=0)
            vm_a = torch.cat([blk_mask, torch.ones((1,), dtype=torch.bool, device=dev)], dim=0)
            mx = _mix_masked(all_n_a, vm_a, attn_q)
            if is_swa:
                in0 = in1 = in2 = mx[:, 0, :]
            else:
                in0, in1, in2 = mx[:, 0, :], mx[:, 1, :], mx[:, 2, :]
        else:
            in0 = in1 = in2 = residual

        if has_msgs:
            D_c = bank_all_n.shape[-1]
            bnt = bank_all_n.permute(1, 0, 2)  # [T, 2, D]
            bsc = (bnt.unsqueeze(1) * cp_msg_q.to(torch.float32).unsqueeze(0).unsqueeze(2)).sum(dim=-1) / math.sqrt(D_c)
            bw = torch.softmax(bsc, dim=-1)
            msgs = (bw.unsqueeze(-1) * bnt.unsqueeze(1)).sum(dim=2)  # [T, 4, D]
            in0 = _ctrl(in0, msgs[:, 0, :], c_attn_d, c_attn_g, c_attn_f)
            in1 = _ctrl(in1, msgs[:, 1, :], c_k_d, c_k_g, c_k_f)
            in2 = _ctrl(in2, msgs[:, 2, :], c_v_d, c_v_g, c_v_f)
            msg_mlp = msgs[:, 3, :]
        else:
            msg_mlp = residual

        if is_swa:
            in0 = _rms(in0, n0_w)
            if has_msgs:
                in1 = _rms(in1, n0_w)
                in2 = _rms(in2, n0_w)
            else:
                in1 = in2 = in0
        else:
            in0 = _rms(in0, n0_w)
            in1 = _rms(in1, n1_w)
            in2 = _rms(in2, n2_w)

        q_raw = _mm(in0, wq).reshape(T, n_head, hd)
        k_raw = _mm(in1, wk)
        v_raw = _mm(in2, wv)
        rel_q_raw = _mm(in0, wr).reshape(T, n_head, d_rel)
        sinks = _mm(in0, sink_proj)
        gate_a = _mm(in0, gate_attn)

        if is_swa:
            k_sc, kh_ext = _sconv(k_raw, k_sw, k_hist, None)
            v_sc, vh_ext = _sconv(v_raw, v_sw, v_hist, None)
        else:
            k_sc, kh_ext = _sconv(k_raw, k_sw, k_hist, _mm(in1, k_dyn_w))
            v_sc, vh_ext = _sconv(v_raw, v_sw, v_hist, _mm(in2, v_dyn_w))

        q = _l2(q_raw, q_sc, l2_thr)
        k = _l2(k_sc.reshape(T, n_kv, hd), None, l2_thr)
        v = _rms(v_sc.reshape(T, n_kv, hd))
        rel_q = _l2(rel_q_raw, r_sc, rel_l2_thr)

        if not is_swa:
            r = torch.clamp((positions.to(torch.float32) + 1.0) / float(log_n_floor), min=1.0)
            tau = 1.0 + log_alpha * torch.log(r)
            q = q * tau[:, None, None] * inv_sqrt_hd
            rel_q = rel_q * tau[:, None, None]
        else:
            q = q * inv_sqrt_hd

        rel_base = torch.einsum("thd,dr->thr", rel_q.to(torch.bfloat16), rel_proj.to(torch.bfloat16)).to(torch.float32)
        rel_logits = torch.cat([rel_base, torch.zeros((T, n_head, 1), dtype=torch.float32, device=dev)], dim=-1)

        cap = k_cache.shape[0]
        if is_swa:
            write_slots = positions % cap
            k_cache[write_slots] = k.to(k_cache.dtype)
            v_cache[write_slots] = v.to(v_cache.dtype)
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            valid = (key_pos >= 0) & (dist < cap)
        else:
            k_cache[positions] = k.to(k_cache.dtype)
            v_cache[positions] = v.to(v_cache.dtype)
            dist = positions.unsqueeze(1) - slot_ids.unsqueeze(0)
            valid = dist >= 0
        rel_idx = torch.clamp(dist, 0, rel_ext)

        q_g = q.reshape(T, n_kv, n_rep, hd).to(torch.bfloat16)
        scores = torch.einsum("tgrd,sgd->tgrs", q_g, k_cache.to(torch.bfloat16)).to(torch.float32).reshape(T, n_head, cap)
        rel_bias = torch.gather(rel_logits, 2, rel_idx.unsqueeze(1).expand(T, n_head, cap))
        scores = torch.where(valid.unsqueeze(1), scores + rel_bias, torch.full_like(scores, -1e30))
        probs = torch.softmax(torch.cat([scores, sinks.unsqueeze(-1)], dim=-1), dim=-1)[..., :-1]
        attn_out = torch.einsum(
            "tgrs,sgd->tgrd", probs.reshape(T, n_kv, n_rep, cap).to(torch.bfloat16), v_cache.to(torch.bfloat16)
        ).to(torch.float32).reshape(T, n_head * hd)

        o_proj = _mm(attn_out * torch.sigmoid(gate_a), wo)
        a_sconv, ah_ext = _sconv(o_proj, attn_sconv, attn_hist, None)

        cur_mid = a_sconv if is_blk_bnd else (residual + a_sconv)
        cur_mid_n = _rms(cur_mid)

        if is_blk_bnd:
            all_n_m = torch.cat([blocks_n, cur_n.unsqueeze(0), cur_mid_n.unsqueeze(0)], dim=0)
            vm_m = torch.cat([blk_mask, torch.ones((2,), dtype=torch.bool, device=dev)], dim=0)
        else:
            all_n_m = torch.cat([blocks_n, cur_mid_n.unsqueeze(0)], dim=0)
            vm_m = torch.cat([blk_mask, torch.ones((1,), dtype=torch.bool, device=dev)], dim=0)
        mlp_in = _mix_masked(all_n_m, vm_m, mlp_q)[:, 0, :]

        if has_msgs:
            mlp_in = _ctrl(mlp_in, msg_mlp, c_mlp_d, c_mlp_g, c_mlp_f)

        h = _rms(mlp_in, mlp_norm)
        r_logits = _mm(h, router_w)
        r_probs = torch.sigmoid(r_logits)
        r_scores = r_probs + router_b.to(torch.float32).unsqueeze(0)
        _, top_idx = torch.topk(r_scores, top_k, dim=-1)
        top_p = torch.gather(r_probs, -1, top_idx)
        top_w = top_p * (routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
        if is_decode:
            return cur_mid, h, top_idx, top_w, kh_ext[1:4], vh_ext[1:4], ah_ext[1:4], cur_n
        return cur_mid, h, top_idx, top_w, kh_ext, vh_ext, ah_ext, cur_n

    return _fn


def inkling2_visit_attn_to_router_fast(
    cur: torch.Tensor,
    blocks_n: torch.Tensor,
    n_blk: int,
    layer: Any,
    attn_q: Optional[torch.Tensor],
    mlp_q: torch.Tensor,
    bank_all_n: Optional[torch.Tensor],
    cp_msg_q: Optional[torch.Tensor],
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    attn_hist: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    is_blk_bnd: bool,
    cfg: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-graph compiled Inkling-2-Mini visit from AttnRes + controllers + attention + KV update + router (~0.25 ms)."""
    dev = cur.device
    has_prev = attn_q is not None
    has_msgs = bank_all_n is not None and cp_msg_q is not None
    is_decode = int(cur.shape[0]) == 1
    n_head, n_kv, hd, d_rel = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel
    cap = int(k_cache.shape[0])
    key = (
        f"ink2_visit_{n_head}_{n_kv}_{hd}_{d_rel}_{int(layer.is_swa)}_"
        f"{int(has_prev)}_{int(has_msgs)}_{int(is_blk_bnd)}_{int(is_decode)}_{cap}_{cfg.num_experts_per_tok}"
    )
    fn = _get_compiled(
        key,
        _make_inkling2_visit_attn_to_router_fn(
            n_head, n_kv, hd, d_rel, cfg.rel_extent,
            layer.is_swa, has_prev, has_msgs, is_blk_bnd, is_decode,
            cfg.l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps,
            cfg.log_pos_n_floor, cfg.log_pos_alpha,
            cfg.num_experts_per_tok, cfg.routed_scaling_factor,
        ),
        dev,
    )
    blk_mask = _get_ink2_blk_mask(dev, n_blk)
    mq = mlp_q if mlp_q.ndim == 2 else mlp_q.unsqueeze(0)
    aq = (attn_q if attn_q.ndim == 2 else attn_q.unsqueeze(0)) if has_prev else mq
    dummy = mq
    if has_msgs:
        ca_d, ca_g, ca_f = layer.ctrl_attn.down_weight, layer.ctrl_attn.gain_weight, layer.ctrl_attn.forget_weight
        ck_d, ck_g, ck_f = layer.ctrl_k.down_weight, layer.ctrl_k.gain_weight, layer.ctrl_k.forget_weight
        cv_d, cv_g, cv_f = layer.ctrl_v.down_weight, layer.ctrl_v.gain_weight, layer.ctrl_v.forget_weight
        cm_d, cm_g, cm_f = layer.ctrl_mlp.down_weight, layer.ctrl_mlp.gain_weight, layer.ctrl_mlp.forget_weight
        b_n, cp_q = bank_all_n, cp_msg_q
    else:
        ca_d = ca_g = ca_f = ck_d = ck_g = ck_f = cv_d = cv_g = cv_f = cm_d = cm_g = cm_f = dummy
        b_n = blocks_n
        cp_q = dummy
    if layer.is_swa:
        n0_w = n1_w = n2_w = layer.attn_norm
        k_dw = v_dw = dummy
    else:
        n0_w, n1_w, n2_w = layer.q_input_norm, layer.k_input_norm, layer.v_input_norm
        k_dw, v_dw = layer.k_sconv_proj, layer.v_sconv_proj
    q_sc = getattr(layer, "q_sc_3d", None)
    if q_sc is None:
        q_sc = layer.q_l2_scale.reshape(1, -1, hd) if layer.q_l2_scale.numel() == n_head * hd else layer.q_l2_scale.reshape(1, 1, hd)
    r_sc = getattr(layer, "r_sc_3d", None)
    if r_sc is None:
        r_sc = layer.rel_l2_scale.reshape(1, -1, d_rel) if layer.rel_l2_scale.numel() == n_head * d_rel else layer.rel_l2_scale.reshape(1, 1, d_rel)
    return fn(
        cur, blocks_n, blk_mask, aq, mq, b_n, cp_q,
        ca_d, ca_g, ca_f, ck_d, ck_g, ck_f, cv_d, cv_g, cv_f, cm_d, cm_g, cm_f,
        n0_w, n1_w, n2_w,
        layer.wq, layer.wk, layer.wv, layer.wo, layer.wr, layer.attn_sink_proj, layer.gate_attn,
        layer.k_sconv_static, layer.v_sconv_static, layer.attn_sconv,
        k_dw, v_dw, q_sc, r_sc, layer.rel_logits_proj,
        k_hist, v_hist, attn_hist, k_cache, v_cache, positions, slot_ids,
        layer.mlp_norm, layer.router_w, layer.router_b,
    )


def _make_inkling2_visit_pinned_decode_fn(
    n_head: int, n_kv: int, hd: int, d_rel: int, rel_ext: int,
    is_swa: bool, has_prev: bool, has_msgs: bool, is_blk_bnd: bool,
    l2_thr: float, rel_l2_thr: float, eps: float, log_n_floor: int, log_alpha: float,
    top_k: int, routed_scale: float, dec_post_op: Callable,
) -> Callable:
    base_fn = _make_inkling2_visit_attn_to_router_fn(
        n_head, n_kv, hd, d_rel, rel_ext,
        is_swa, has_prev, has_msgs, is_blk_bnd, True,
        l2_thr, rel_l2_thr, eps, log_n_floor, log_alpha,
        top_k, routed_scale,
    )

    def _fn(
        cur: torch.Tensor,
        blocks_n: torch.Tensor,
        blk_mask: torch.Tensor,
        attn_q: torch.Tensor,
        mlp_q: torch.Tensor,
        bank_all_n: torch.Tensor,
        cp_msg_q: torch.Tensor,
        c_attn_d: torch.Tensor, c_attn_g: torch.Tensor, c_attn_f: torch.Tensor,
        c_k_d: torch.Tensor, c_k_g: torch.Tensor, c_k_f: torch.Tensor,
        c_v_d: torch.Tensor, c_v_g: torch.Tensor, c_v_f: torch.Tensor,
        c_mlp_d: torch.Tensor, c_mlp_g: torch.Tensor, c_mlp_f: torch.Tensor,
        n0_w: torch.Tensor, n1_w: torch.Tensor, n2_w: torch.Tensor,
        wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wo: torch.Tensor,
        wr: torch.Tensor, sink_proj: torch.Tensor, gate_attn: torch.Tensor,
        k_sw: torch.Tensor, v_sw: torch.Tensor, attn_sconv: torch.Tensor,
        k_dyn_w: torch.Tensor, v_dyn_w: torch.Tensor,
        q_sc: torch.Tensor, r_sc: torch.Tensor, rel_proj: torch.Tensor,
        k_hist: torch.Tensor, v_hist: torch.Tensor, attn_hist: torch.Tensor,
        k_cache: torch.Tensor, v_cache: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        mlp_norm: torch.Tensor, router_w: torch.Tensor, router_b: torch.Tensor,
        hbm_pool: torch.Tensor, base_off: torch.Tensor,
        mlp_sconv_f32: torch.Tensor, mlp_hist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cur_mid, h, top_idx, top_w, kh_new, vh_new, ah_new, cur_n = base_fn(
            cur, blocks_n, blk_mask, attn_q, mlp_q, bank_all_n, cp_msg_q,
            c_attn_d, c_attn_g, c_attn_f, c_k_d, c_k_g, c_k_f, c_v_d, c_v_g, c_v_f, c_mlp_d, c_mlp_g, c_mlp_f,
            n0_w, n1_w, n2_w,
            wq, wk, wv, wo, wr, sink_proj, gate_attn,
            k_sw, v_sw, attn_sconv, k_dyn_w, v_dyn_w, q_sc, r_sc, rel_proj,
            k_hist, v_hist, attn_hist, k_cache, v_cache, positions, slot_ids,
            mlp_norm, router_w, router_b,
        )
        pinned_slots = top_idx[0].to(torch.int32) + base_off
        cur_out, mh_new = dec_post_op(
            hbm_pool, pinned_slots, h[0], top_w[0], cur_mid, mlp_sconv_f32, mlp_hist,
        )
        return cur_out, kh_new, vh_new, ah_new, mh_new, cur_n

    return _fn


def inkling2_visit_pinned_decode_fast(
    cur: torch.Tensor,
    blocks_n: torch.Tensor,
    n_blk: int,
    layer: Any,
    attn_q: Optional[torch.Tensor],
    mlp_q: torch.Tensor,
    bank_all_n: Optional[torch.Tensor],
    cp_msg_q: Optional[torch.Tensor],
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    attn_hist: torch.Tensor,
    mlp_hist: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_ids: torch.Tensor,
    hbm_pool: torch.Tensor,
    base_off: torch.Tensor,
    layout: dict,
    kind: str,
    *,
    is_blk_bnd: bool,
    cfg: Any,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-D2H-sync whole-visit decode graph: AttnRes + attention + router + Pallas VMEM MoE + mlp ShortConv-4."""
    dev = cur.device
    ops = _get_inkling2_pallas_ops(layout, kind, cfg.situ_beta, cfg.situ_linear_bound)
    if ops is None:
        return None
    has_prev = attn_q is not None
    has_msgs = bank_all_n is not None and cp_msg_q is not None
    n_head, n_kv, hd, d_rel = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel
    cap = int(k_cache.shape[0])
    key = (
        f"ink2_pindec_{kind}_{n_head}_{n_kv}_{hd}_{d_rel}_{int(layer.is_swa)}_"
        f"{int(has_prev)}_{int(has_msgs)}_{int(is_blk_bnd)}_{cap}_{cfg.num_experts_per_tok}"
    )
    fn = _get_compiled(
        key,
        _make_inkling2_visit_pinned_decode_fn(
            n_head, n_kv, hd, d_rel, cfg.rel_extent,
            layer.is_swa, has_prev, has_msgs, is_blk_bnd,
            cfg.l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps,
            cfg.log_pos_n_floor, cfg.log_pos_alpha,
            cfg.num_experts_per_tok, cfg.routed_scaling_factor,
            ops["dec_post"],
        ),
        dev,
    )
    blk_mask = _get_ink2_blk_mask(dev, n_blk)
    mq = mlp_q if mlp_q.ndim == 2 else mlp_q.unsqueeze(0)
    aq = (attn_q if attn_q.ndim == 2 else attn_q.unsqueeze(0)) if has_prev else mq
    dummy = mq
    if has_msgs:
        ca_d, ca_g, ca_f = layer.ctrl_attn.down_weight, layer.ctrl_attn.gain_weight, layer.ctrl_attn.forget_weight
        ck_d, ck_g, ck_f = layer.ctrl_k.down_weight, layer.ctrl_k.gain_weight, layer.ctrl_k.forget_weight
        cv_d, cv_g, cv_f = layer.ctrl_v.down_weight, layer.ctrl_v.gain_weight, layer.ctrl_v.forget_weight
        cm_d, cm_g, cm_f = layer.ctrl_mlp.down_weight, layer.ctrl_mlp.gain_weight, layer.ctrl_mlp.forget_weight
        b_n, cp_q = bank_all_n, cp_msg_q
    else:
        ca_d = ca_g = ca_f = ck_d = ck_g = ck_f = cv_d = cv_g = cv_f = cm_d = cm_g = cm_f = dummy
        b_n = blocks_n
        cp_q = dummy
    if layer.is_swa:
        n0_w = n1_w = n2_w = layer.attn_norm
        k_dw = v_dw = dummy
    else:
        n0_w, n1_w, n2_w = layer.q_input_norm, layer.k_input_norm, layer.v_input_norm
        k_dw, v_dw = layer.k_sconv_proj, layer.v_sconv_proj
    q_sc = getattr(layer, "q_sc_3d", None)
    if q_sc is None:
        q_sc = layer.q_l2_scale.reshape(1, -1, hd) if layer.q_l2_scale.numel() == n_head * hd else layer.q_l2_scale.reshape(1, 1, hd)
    r_sc = getattr(layer, "r_sc_3d", None)
    if r_sc is None:
        r_sc = layer.rel_l2_scale.reshape(1, -1, d_rel) if layer.rel_l2_scale.numel() == n_head * d_rel else layer.rel_l2_scale.reshape(1, 1, d_rel)
    mlp_sconv_f32 = getattr(layer, "mlp_sconv_f32", None)
    if mlp_sconv_f32 is None:
        mlp_sconv_f32 = layer.mlp_sconv.to(torch.float32)
    return fn(
        cur, blocks_n, blk_mask, aq, mq, b_n, cp_q,
        ca_d, ca_g, ca_f, ck_d, ck_g, ck_f, cv_d, cv_g, cv_f, cm_d, cm_g, cm_f,
        n0_w, n1_w, n2_w,
        layer.wq, layer.wk, layer.wv, layer.wo, layer.wr, layer.attn_sink_proj, layer.gate_attn,
        layer.k_sconv_static, layer.v_sconv_static, layer.attn_sconv,
        k_dw, v_dw, q_sc, r_sc, layer.rel_logits_proj,
        k_hist, v_hist, attn_hist, k_cache, v_cache, positions, slot_ids,
        layer.mlp_norm, layer.router_w, layer.router_b,
        hbm_pool, base_off, mlp_sconv_f32, mlp_hist,
    )


def _make_inkling2_final_unembed_fn(out_limit: int, eps: float, softcap: float, is_decode: bool) -> Callable:
    def _fn(
        cur: torch.Tensor,
        blocks_n: torch.Tensor,
        blk_mask: torch.Tensor,
        out_q: torch.Tensor,
        final_norm_w: torch.Tensor,
        unembed_w: torch.Tensor,
    ) -> torch.Tensor:
        cf = cur.to(torch.float32)
        D = cf.shape[-1]
        cur_n = cf * torch.rsqrt(torch.mean(cf * cf, dim=-1, keepdim=True) + eps)
        all_n = torch.cat([blocks_n, cur_n.unsqueeze(0)], dim=0).permute(1, 0, 2)  # [T, 5, D]
        vm = torch.cat([blk_mask, torch.ones((1,), dtype=torch.bool, device=cur.device)], dim=0)
        sc = (all_n * out_q.to(torch.float32).unsqueeze(0).unsqueeze(0)).sum(dim=-1) / math.sqrt(D)
        sc = torch.where(vm.unsqueeze(0), sc, torch.full_like(sc, -1e30))
        h_out = (torch.softmax(sc, dim=-1).unsqueeze(-1) * all_n).sum(dim=1)  # [T, D]
        hn = (h_out * torch.rsqrt(torch.mean(h_out * h_out, dim=-1, keepdim=True) + eps) * final_norm_w.to(torch.float32)).to(torch.bfloat16)
        z = torch.matmul(hn, unembed_w[:out_limit].transpose(-1, -2)).to(torch.float32)
        return softcap * torch.tanh(z / softcap)

    return _fn


def inkling2_final_unembed_fast(
    cur: torch.Tensor,
    blocks_n: torch.Tensor,
    n_blk: int,
    out_q: torch.Tensor,
    final_norm_w: torch.Tensor,
    unembed_w: torch.Tensor,
    *,
    out_limit: int,
    eps: float,
    softcap: float,
) -> torch.Tensor:
    """Single-graph final AttnRes output mix + final_norm + 200K BF16 unembed + softcap."""
    dev = cur.device
    is_decode = int(cur.shape[0]) == 1
    q1 = out_q[0] if out_q.ndim == 2 else out_q
    blk_mask = _get_ink2_blk_mask(dev, n_blk)
    key = f"ink2_funemb_{out_limit}_{int(unembed_w.shape[1])}_{softcap:.3g}_{int(is_decode)}"
    fn = _get_compiled(key, _make_inkling2_final_unembed_fn(out_limit, eps, softcap, is_decode), dev)
    return fn(cur, blocks_n, blk_mask, q1, final_norm_w, unembed_w)


def _make_inkling2_unembed_fn(out_limit: int, eps: float, softcap: float) -> Callable:
    def _fn(h_sel: torch.Tensor, final_norm_w: torch.Tensor, unembed_w: torch.Tensor) -> torch.Tensor:
        hf = h_sel.to(torch.float32)
        hn = (hf * torch.rsqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + eps) * final_norm_w.to(torch.float32)).to(torch.bfloat16)
        z = torch.matmul(hn, unembed_w[:out_limit].transpose(-1, -2)).to(torch.float32)
        return softcap * torch.tanh(z / softcap)
    return _fn


def inkling2_unembed_fast(
    h_sel: torch.Tensor,
    final_norm_w: torch.Tensor,
    unembed_w: torch.Tensor,
    *,
    out_limit: int,
    eps: float,
    softcap: float,
) -> torch.Tensor:
    """Single-graph 1-shot final_norm + 200K BF16 unembed + softcap (~1.24 ms vs 4.04 ms chunked)."""
    key = f"ink2_unemb_{out_limit}_{int(unembed_w.shape[1])}_{softcap:.3g}"
    fn = _get_compiled(key, _make_inkling2_unembed_fn(out_limit, eps, softcap), h_sel.device)
    return fn(h_sel, final_norm_w, unembed_w)


# ---------------------------------------------------------------------------
# 14. Compiled Mistral-5 NemoChonk-Nano Kernels (GDP + DSA + Wide MoE)
# ---------------------------------------------------------------------------

def _gdp_decode_step_impl(
    q_h: torch.Tensor,    # [1, H, dk]
    k_h: torch.Tensor,    # [1, H, n_hh, dk]
    v_h: torch.Tensor,    # [1, H, n_hh, dv]
    decay: torch.Tensor,  # [1, H]
    beta: torch.Tensor,   # [1, H, n_hh]
    S: torch.Tensor,      # [H, dv, dk]
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_hh = k_h.shape[2]
    cur = S * decay[0][:, None, None]
    for hh in range(n_hh):
        kt = k_h[0, :, hh, :]
        vt = v_h[0, :, hh, :]
        bt = beta[0, :, hh]
        kv = (cur * kt.unsqueeze(1)).sum(dim=-1)
        delta = (vt - kv) * bt.unsqueeze(-1)
        cur = cur + delta.unsqueeze(-1) * kt.unsqueeze(1)
    ot = (cur * q_h[0].unsqueeze(1)).sum(dim=-1)
    return ot.unsqueeze(0), cur


def _make_gdp_scan_fn(chunk_t: int, n_hh: int) -> Callable:
    def _fn(
        q_h: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        S: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outs = []
        cur = S
        for t in range(chunk_t):
            cur = cur * decay[t][:, None, None]
            for hh in range(n_hh):
                kt = k_h[t, :, hh, :]
                vt = v_h[t, :, hh, :]
                bt = beta[t, :, hh]
                kv = (cur * kt.unsqueeze(1)).sum(dim=-1)
                delta = (vt - kv) * bt.unsqueeze(-1)
                cur = cur + delta.unsqueeze(-1) * kt.unsqueeze(1)
            outs.append((cur * q_h[t].unsqueeze(1)).sum(dim=-1))
        return torch.stack(outs, dim=0), cur

    return _fn


def gdp_recurrence_fast(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
    *,
    valid_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compiled Gated Delta Product recurrence (T=1 single-step or unrolled chunk scan)."""
    T = int(q_h.shape[0])
    n_hh = int(k_h.shape[2])
    dev = q_h.device
    if valid_len is not None and valid_len < T:
        vm = torch.arange(T, device=dev) < valid_len
        decay = torch.where(vm.unsqueeze(-1), decay, torch.ones_like(decay))
        beta = torch.where(vm[:, None, None], beta, torch.zeros_like(beta))
    if T == 1:
        fn = _get_compiled(f"gdp_dec_{n_hh}", _gdp_decode_step_impl, dev)
        return fn(q_h, k_h, v_h, decay, beta, S)
    outs = []
    cur = S
    pos = 0
    while pos < T:
        rem = T - pos
        step = 16 if rem >= 16 else (8 if rem >= 8 else (4 if rem >= 4 else (2 if rem >= 2 else 1)))
        fn = _get_compiled(f"gdp_scan_{step}_{n_hh}", _make_gdp_scan_fn(step, n_hh), dev)
        oc, cur = fn(
            q_h[pos : pos + step], k_h[pos : pos + step], v_h[pos : pos + step],
            decay[pos : pos + step], beta[pos : pos + step], cur,
        )
        outs.append(oc)
        pos += step
    return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)), cur


def _make_nemochonk_gdp_pre_fn(
    H: int, dk: int, dv: int, n_hh: int, has_lb: bool, lb_val: float, eps: float
) -> Callable:
    inv_sqrt_dk = 1.0 / math.sqrt(dk)

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _conv4(x: torch.Tensor, w: torch.Tensor, hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        ext = torch.cat([hist, x.to(torch.float32)], dim=0)
        y = (
            ext[0:T] * w[:, 0].unsqueeze(0)
            + ext[1 : T + 1] * w[:, 1].unsqueeze(0)
            + ext[2 : T + 2] * w[:, 2].unsqueeze(0)
            + ext[3 : T + 3] * w[:, 3].unsqueeze(0)
        )
        return F.silu(y), ext

    def _fn(
        streams: torch.Tensor, read_logit: torch.Tensor, attn_norm: torch.Tensor,
        wq_q: torch.Tensor, wq_s: torch.Tensor,
        wk_q: torch.Tensor, wk_s: torch.Tensor,
        wv_q: torch.Tensor, wv_s: torch.Tensor,
        wz_q: torch.Tensor, wz_s: torch.Tensor,
        wd_q: torch.Tensor, wd_s: torch.Tensor,
        wb_q: torch.Tensor, wb_s: torch.Tensor,
        qc_w: torch.Tensor, kc_w: torch.Tensor, vc_w: torch.Tensor,
        q_hist: torch.Tensor, k_hist: torch.Tensor, v_hist: torch.Tensor,
        A_log: torch.Tensor, dt_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = streams.shape[0]
        w_r = torch.sigmoid(read_logit.to(torch.float32))
        mixed = (w_r.view(1, -1, 1) * streams).sum(dim=1)
        x = mixed * torch.rsqrt(torch.mean(mixed * mixed, dim=-1, keepdim=True) + eps) * attn_norm.to(torch.float32)
        xb = x.to(torch.bfloat16)

        q_c, q_ext = _conv4(_int8_mm(xb, wq_q, wq_s), qc_w, q_hist)
        k_c, k_ext = _conv4(_int8_mm(xb, wk_q, wk_s), kc_w, k_hist)
        v_c, v_ext = _conv4(_int8_mm(xb, wv_q, wv_s), vc_w, v_hist)
        z = _int8_mm(xb, wz_q, wz_s)
        dec_raw = _int8_mm(xb, wd_q, wd_s)
        beta_raw = _int8_mm(xb, wb_q, wb_s)

        q_h = q_c.reshape(T, H, dk)
        q_h = q_h * torch.rsqrt(torch.sum(q_h * q_h, dim=-1, keepdim=True) + 1e-6) * inv_sqrt_dk
        k_h = k_c.reshape(T, H, n_hh, dk)
        k_h = k_h * torch.rsqrt(torch.sum(k_h * k_h, dim=-1, keepdim=True) + 1e-6)
        v_h = v_c.reshape(T, H, n_hh, dv)
        beta = torch.sigmoid(beta_raw.reshape(T, H, n_hh))

        neg_exp_a = -torch.exp(A_log.to(torch.float32))
        d_in = dec_raw + dt_bias.to(torch.float32).unsqueeze(0)
        sp = torch.where(d_in > 20.0, d_in, torch.log1p(torch.exp(torch.clamp(d_in, max=20.0))))
        log_dec = neg_exp_a.unsqueeze(0) * sp
        if has_lb:
            log_dec = torch.clamp(log_dec, min=lb_val)
        decay = torch.exp(log_dec)
        return q_h, k_h, v_h, decay, beta, z, q_ext, k_ext, v_ext

    return _fn


def _make_nemochonk_gdp_post_fn(H: int, dv: int, eps: float, max_forget: float) -> Callable:
    def _fn(
        streams: torch.Tensor, o: torch.Tensor, z: torch.Tensor, o_norm: torch.Tensor,
        wo_q: torch.Tensor, wo_s: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor,
    ) -> torch.Tensor:
        T = o.shape[0]
        g = o * F.silu(z.reshape(T, H, dv))
        o_n = (g * torch.rsqrt(torch.mean(g * g, dim=-1, keepdim=True) + eps) * o_norm.reshape(1, H, dv)).reshape(T, H * dv)
        upd = torch.matmul(o_n.to(torch.bfloat16), wo_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * wo_s.to(torch.float32)
        wf = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
        rf = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit.to(torch.float32))
        return streams * rf[None, :, None] + upd.unsqueeze(1) * wf[None, :, None]

    return _fn


def nemochonk_gdp_block_fast(
    streams: torch.Tensor, blk: Any, q_hist: torch.Tensor, k_hist: torch.Tensor, v_hist: torch.Tensor,
    ssm_st: torch.Tensor, cfg: Any, *, valid_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compiled NemoChonk GDP block (wide read + 6 INT8 proj + 3x conv4 + GDP scan + o_norm + wide write)."""
    m = blk.mixer
    H, dk, dv, n_hh = cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_num_householder
    pre_key = f"nc_gdp_pre_{H}_{dk}_{dv}_{n_hh}_{int(cfg.has_gdp_decay_lower_bound)}_{cfg.norm_eps:.2g}"
    pre_fn = _get_compiled(
        pre_key,
        _make_nemochonk_gdp_pre_fn(H, dk, dv, n_hh, cfg.has_gdp_decay_lower_bound, cfg.gdp_decay_lower_bound, cfg.norm_eps),
        streams.device,
    )
    q_h, k_h, v_h, decay, beta, z, q_ext, k_ext, v_ext = pre_fn(
        streams, blk.attn_conn.read_logit, blk.attn_norm,
        m["wq"].q, m["wq"].scale, m["wk"].q, m["wk"].scale, m["wv"].q, m["wv"].scale,
        m["wo_gate"].q, m["wo_gate"].scale, m["w_decay"].q, m["w_decay"].scale, m["w_beta"].q, m["w_beta"].scale,
        blk.get_buffer("q_conv1d"), blk.get_buffer("k_conv1d"), blk.get_buffer("v_conv1d"),
        q_hist, k_hist, v_hist, blk.get_buffer("A_log"), blk.get_buffer("dt_bias"),
    )
    o, ssm_new = gdp_recurrence_fast(q_h, k_h, v_h, decay, beta, ssm_st, valid_len=valid_len)
    post_key = f"nc_gdp_post_{H}_{dv}_{cfg.norm_eps:.2g}_{cfg.wide_max_forget:.3g}"
    post_fn = _get_compiled(post_key, _make_nemochonk_gdp_post_fn(H, dv, cfg.norm_eps, cfg.wide_max_forget), streams.device)
    streams_new = post_fn(
        streams, o, z, blk.get_buffer("o_norm"), m["wo"].q, m["wo"].scale,
        blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
    )
    return (
        streams_new,
        q_ext[valid_len : valid_len + 3],
        k_ext[valid_len : valid_len + 3],
        v_ext[valid_len : valid_len + 3],
        ssm_new,
    )


def _make_nemochonk_dsa_pre_fn(n_head: int, hd: int, eps: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        streams: torch.Tensor, read_logit: torch.Tensor, attn_norm: torch.Tensor,
        wq_q: torch.Tensor, wq_s: torch.Tensor,
        wk_q: torch.Tensor, wk_s: torch.Tensor,
        wv_q: torch.Tensor, wv_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = streams.shape[0]
        w_r = torch.sigmoid(read_logit.to(torch.float32))
        mixed = (w_r.view(1, -1, 1) * streams).sum(dim=1)
        xb = (mixed * torch.rsqrt(torch.mean(mixed * mixed, dim=-1, keepdim=True) + eps) * attn_norm.to(torch.float32)).to(torch.bfloat16)
        return _int8_mm(xb, wq_q, wq_s).reshape(T, n_head, hd), _int8_mm(xb, wk_q, wk_s), _int8_mm(xb, wv_q, wv_s)

    return _fn


def _make_nemochonk_dsa_post_fn(n_head: int, hd: int, max_forget: float) -> Callable:
    inv_sqrt_hd = 1.0 / math.sqrt(hd)

    def _fn(
        streams: torch.Tensor, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        wo_q: torch.Tensor, wo_s: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor,
    ) -> torch.Tensor:
        T = q.shape[0]
        scores = torch.einsum("thd,sd->ths", q.to(torch.bfloat16), k_cache.to(torch.bfloat16)).to(torch.float32) * inv_sqrt_hd
        causal = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
        scores = torch.where(causal.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("ths,sd->thd", probs.to(torch.bfloat16), v_cache.to(torch.bfloat16)).reshape(T, n_head * hd)
        upd = torch.matmul(attn_out, wo_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * wo_s.to(torch.float32)
        wf = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
        rf = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit.to(torch.float32))
        return streams * rf[None, :, None] + upd.unsqueeze(1) * wf[None, :, None]

    return _fn


def nemochonk_dsa_pre_fast(streams: torch.Tensor, blk: Any, cfg: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = blk.mixer
    fn = _get_compiled(
        f"nc_dsa_pre_{cfg.n_heads}_{cfg.head_dim}_{cfg.norm_eps:.2g}",
        _make_nemochonk_dsa_pre_fn(cfg.n_heads, cfg.head_dim, cfg.norm_eps),
        streams.device,
    )
    return fn(
        streams, blk.attn_conn.read_logit, blk.attn_norm,
        m["wq"].q, m["wq"].scale, m["wk"].q, m["wk"].scale, m["wv"].q, m["wv"].scale,
    )


def nemochonk_dsa_post_fast(
    streams: torch.Tensor, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    positions: torch.Tensor, slot_ids: torch.Tensor, blk: Any, cfg: Any,
) -> torch.Tensor:
    m = blk.mixer
    fn = _get_compiled(
        f"nc_dsa_post_{cfg.n_heads}_{cfg.head_dim}_{cfg.wide_max_forget:.3g}_{k_cache.shape[0]}",
        _make_nemochonk_dsa_post_fn(cfg.n_heads, cfg.head_dim, cfg.wide_max_forget),
        streams.device,
    )
    return fn(
        streams, q, k_cache, v_cache, positions, slot_ids,
        m["wo"].q, m["wo"].scale, blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
    )


def _make_nemochonk_shortcut_router_fn(
    top_k: int, routed_scale: float, bias_in_score: bool, eps: float
) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        streams: torch.Tensor, read_logit: torch.Tensor, pre_norm: torch.Tensor,
        gate_q: torch.Tensor, gate_s: torch.Tensor, router_b: torch.Tensor,
        dn_q: torch.Tensor, dn_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_r = torch.sigmoid(read_logit.to(torch.float32))
        mixed = (w_r.view(1, -1, 1) * streams).sum(dim=1)
        xb = (mixed * torch.rsqrt(torch.mean(mixed * mixed, dim=-1, keepdim=True) + eps) * pre_norm.to(torch.float32)).to(torch.bfloat16)
        r_logits = _int8_mm(xb, gate_q, gate_s)
        probs = torch.sigmoid(r_logits)
        scores = (probs + router_b.unsqueeze(0)) if bias_in_score else (r_logits + router_b.unsqueeze(0))
        _, top_idx = torch.topk(scores, top_k, dim=-1)
        top_p = torch.gather(probs, -1, top_idx)
        top_w = top_p * (routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
        latent = _int8_mm(xb, dn_q, dn_s)
        return top_idx, top_w, latent

    return _fn


def nemochonk_shortcut_router_fast(streams: torch.Tensor, blk: Any, cfg: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"nc_scr_{cfg.num_experts_per_tok}_{cfg.routed_scale:.3g}_{int(cfg.router_bias_in_score_space)}_{cfg.norm_eps:.2g}"
    fn = _get_compiled(
        key,
        _make_nemochonk_shortcut_router_fn(cfg.num_experts_per_tok, cfg.routed_scale, cfg.router_bias_in_score_space, cfg.norm_eps),
        streams.device,
    )
    return fn(
        streams, blk.get_buffer("shortcut_read_logit"), blk.get_buffer("shortcut_pre_norm"),
        blk.ffn_mods["gate"].q, blk.ffn_mods["gate"].scale, blk.get_buffer("router_biases"),
        blk.ffn_mods["down_proj"].q, blk.ffn_mods["down_proj"].scale,
    )


def _make_nemochonk_moe_combine_fn(clamp_scale: float, eps: float, max_forget: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        streams: torch.Tensor, routed_lat: torch.Tensor,
        read_logit: torch.Tensor, ffn_norm: torch.Tensor,
        sh_w1_q: torch.Tensor, sh_w1_s: torch.Tensor,
        sh_w2_q: torch.Tensor, sh_w2_s: torch.Tensor,
        lat_norm: torch.Tensor, up_q: torch.Tensor, up_s: torch.Tensor,
        write_logit: torch.Tensor, ret_logit: torch.Tensor,
    ) -> torch.Tensor:
        w_r = torch.sigmoid(read_logit.to(torch.float32))
        mixed = (w_r.view(1, -1, 1) * streams).sum(dim=1)
        xb = (mixed * torch.rsqrt(torch.mean(mixed * mixed, dim=-1, keepdim=True) + eps) * ffn_norm.to(torch.float32)).to(torch.bfloat16)
        sh_h = _clamped_relu2_f32(_int8_mm(xb, sh_w1_q, sh_w1_s), clamp_scale)
        sh_out = _int8_mm(sh_h.to(torch.bfloat16), sh_w2_q, sh_w2_s)
        rf_n = (routed_lat * torch.rsqrt(torch.mean(routed_lat * routed_lat, dim=-1, keepdim=True) + eps) * lat_norm.to(torch.float32)).to(torch.bfloat16)
        routed_out = _int8_mm(rf_n, up_q, up_s)
        wf = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
        rf = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit.to(torch.float32))
        return streams * rf[None, :, None] + (routed_out + sh_out).unsqueeze(1) * wf[None, :, None]

    return _fn


def nemochonk_moe_combine_fast(streams: torch.Tensor, routed_lat: torch.Tensor, blk: Any, cfg: Any) -> torch.Tensor:
    key = f"nc_mcomb_{cfg.clamp_scale:.3g}_{cfg.norm_eps:.2g}_{cfg.wide_max_forget:.3g}"
    fn = _get_compiled(key, _make_nemochonk_moe_combine_fn(cfg.clamp_scale, cfg.norm_eps, cfg.wide_max_forget), streams.device)
    return fn(
        streams, routed_lat, blk.ffn_conn.read_logit, blk.ffn_norm,
        blk.ffn_mods["shared_w1"].q, blk.ffn_mods["shared_w1"].scale,
        blk.ffn_mods["shared_w2"].q, blk.ffn_mods["shared_w2"].scale,
        blk.get_buffer("latent_norm"), blk.ffn_mods["up_proj"].q, blk.ffn_mods["up_proj"].scale,
        blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
    )


def _make_nemochonk_dense_ffn_fn(clamp_scale: float, eps: float, max_forget: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        streams: torch.Tensor, read_logit: torch.Tensor, ffn_norm: torch.Tensor,
        w1_q: torch.Tensor, w1_s: torch.Tensor, w2_q: torch.Tensor, w2_s: torch.Tensor,
        write_logit: torch.Tensor, ret_logit: torch.Tensor,
    ) -> torch.Tensor:
        w_r = torch.sigmoid(read_logit.to(torch.float32))
        mixed = (w_r.view(1, -1, 1) * streams).sum(dim=1)
        xb = (mixed * torch.rsqrt(torch.mean(mixed * mixed, dim=-1, keepdim=True) + eps) * ffn_norm.to(torch.float32)).to(torch.bfloat16)
        h_d = _clamped_relu2_f32(_int8_mm(xb, w1_q, w1_s), clamp_scale)
        f_out = _int8_mm(h_d.to(torch.bfloat16), w2_q, w2_s)
        wf = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
        rf = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit.to(torch.float32))
        return streams * rf[None, :, None] + f_out.unsqueeze(1) * wf[None, :, None]

    return _fn


def nemochonk_dense_ffn_fast(streams: torch.Tensor, blk: Any, cfg: Any) -> torch.Tensor:
    key = f"nc_dffn_{cfg.clamp_scale:.3g}_{cfg.norm_eps:.2g}_{cfg.wide_max_forget:.3g}"
    fn = _get_compiled(key, _make_nemochonk_dense_ffn_fn(cfg.clamp_scale, cfg.norm_eps, cfg.wide_max_forget), streams.device)
    return fn(
        streams, blk.ffn_conn.read_logit, blk.ffn_norm,
        blk.ffn_mods["w1"].q, blk.ffn_mods["w1"].scale, blk.ffn_mods["w2"].q, blk.ffn_mods["w2"].scale,
        blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
    )


# ---------------------------------------------------------------------------
# 15. Whole-block compiled Qwen4 / Qwen3.8 Kernels (HC + GDN + Router/Shared)
# ---------------------------------------------------------------------------

def _make_qwen4_gdn_block_fn(
    hc: int, D: int, hk: int, hv: int, S: int, modulo_heads: bool, eps: float, is_decode: bool
) -> Callable:
    qk_dim = hk * S
    v_dim = hv * S
    gdn_rep = hv // hk
    inv_sqrt_s = 1.0 / math.sqrt(S)
    inv_hc = 1.0 / float(hc)

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        h: torch.Tensor,
        hc_norm: torch.Tensor,
        hcd_q: torch.Tensor, hcd_s: torch.Tensor,
        hcu_q: torch.Tensor, hcu_s: torch.Tensor,
        hci_q: torch.Tensor, hci_s: torch.Tensor,
        qkv_q: torch.Tensor, qkv_s: torch.Tensor,
        z_q: torch.Tensor, z_s: torch.Tensor,
        w_a: torch.Tensor, w_b: torch.Tensor,
        conv1d: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, gdn_norm: torch.Tensor,
        out_q: torch.Tensor, out_s: torch.Tensor,
        conv_hist: torch.Tensor,
        gdn_st: torch.Tensor,   # [hv, S_k, S_v]
        vmask: torch.Tensor,    # [T, 1] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = h.shape[0]
        hn = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + eps) * (1.0 + hc_norm.reshape(1, hc, D).to(torch.float32))
        hn_flat_b = hn.reshape(T, hc * D).to(torch.bfloat16)
        t_hc = F.silu(_int8_mm(hn_flat_b, hcd_q, hcd_s) * inv_hc)
        u_hc = _int8_mm(t_hc.to(torch.bfloat16), hcu_q, hcu_s).reshape(T, hc, D)
        x = torch.sum(torch.sigmoid(u_hc) * hn, dim=1) * inv_hc
        raw = _int8_mm(hn_flat_b, hci_q, hci_s)

        xb = x.to(torch.bfloat16)
        qkv = _int8_mm(xb, qkv_q, qkv_s)
        z = _int8_mm(xb, z_q, z_s)
        a = torch.matmul(xb, w_a.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        b = torch.matmul(xb, w_b.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

        ext = torch.cat([conv_hist, qkv], dim=0)
        conv_out = (
            ext[0:T] * conv1d[:, 0].unsqueeze(0)
            + ext[1 : T + 1] * conv1d[:, 1].unsqueeze(0)
            + ext[2 : T + 2] * conv1d[:, 2].unsqueeze(0)
            + ext[3 : T + 3] * conv1d[:, 3].unsqueeze(0)
        )
        conv_act = F.silu(conv_out)
        q = conv_act[:, :qk_dim].reshape(T, hk, S)
        k = conv_act[:, qk_dim : 2 * qk_dim].reshape(T, hk, S)
        v = conv_act[:, 2 * qk_dim :].reshape(T, hv, S)
        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + eps)
        if modulo_heads:
            q_exp, k_exp = q.repeat(1, gdn_rep, 1), k.repeat(1, gdn_rep, 1)
        else:
            q_exp, k_exp = q.repeat_interleave(gdn_rep, dim=1), k.repeat_interleave(gdn_rep, dim=1)

        ssm_a = -torch.exp(A_log.to(torch.float32))
        v_a = a + dt_bias.to(torch.float32).unsqueeze(0)
        sp = torch.where(v_a > 20.0, v_a, torch.log1p(torch.exp(torch.clamp(v_a, max=20.0))))
        log_g = sp * ssm_a.unsqueeze(0)
        beta = torch.sigmoid(b)

        st_t = gdn_st.transpose(1, 2)  # [hv, S_v, S_k]
        if is_decode:
            oc, st_new_t = _gdn_decode_step_impl(q_exp, k_exp, v, torch.exp(log_g), beta, st_t, inv_sqrt_s)
        else:
            log_g = torch.where(vmask, log_g, torch.zeros_like(log_g))
            beta = torch.where(vmask, beta, torch.zeros_like(beta))
            oc, st_new_t = _gdn_chunk_wy_impl(q_exp, k_exp, v, log_g, beta, st_t, inv_sqrt_s)

        oc_f = oc.to(torch.float32)
        oc_norm = (
            oc_f * torch.rsqrt(torch.mean(oc_f * oc_f, dim=-1, keepdim=True) + eps) * gdn_norm.reshape(1, 1, S)
        ) * torch.sigmoid(z.reshape(T, hv, S))
        y = _int8_mm(oc_norm.reshape(T, v_dim).to(torch.bfloat16), out_q, out_s)
        wgt = 2.0 * torch.sigmoid(raw * inv_hc)
        return h + y.unsqueeze(1) * wgt.unsqueeze(-1), ext, st_new_t.transpose(1, 2)

    return _fn


def qwen4_gdn_block_fast(
    h: torch.Tensor, layer: Any, conv_hist: torch.Tensor, gdn_st: torch.Tensor, cfg: Any, *, valid_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-graph compiled Qwen4 / Qwen3.8 GDN block (HC read + GDN + sigmoid gate + HC inject)."""
    T = int(h.shape[0])
    dev = h.device
    is_decode = T == 1
    hk, hv, S = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    key = f"q4_gdn_{cfg.hc_count}_{cfg.hidden_size}_{hk}_{hv}_{S}_{int(cfg.gdn_modulo_heads)}_{int(is_decode)}"
    fn = _get_compiled(
        key,
        _make_qwen4_gdn_block_fn(cfg.hc_count, cfg.hidden_size, hk, hv, S, cfg.gdn_modulo_heads, cfg.rms_norm_eps, is_decode),
        dev,
    )
    vmask = (torch.arange(T, device=dev) < valid_len).unsqueeze(-1) if valid_len < T else torch.ones((T, 1), dtype=torch.bool, device=dev)
    hca = layer.hc_attn
    h_new, ext, st_new = fn(
        h, hca.hc_norm,
        hca.down.q, hca.down.scale, hca.up.q, hca.up.scale, hca.inject.q, hca.inject.scale,
        layer.in_proj_qkv.q, layer.in_proj_qkv.scale,
        layer.in_proj_z.q, layer.in_proj_z.scale,
        layer.in_proj_a, layer.in_proj_b,
        layer.conv1d, layer.A_log, layer.dt_bias, layer.gdn_norm,
        layer.out_proj.q, layer.out_proj.scale,
        conv_hist, gdn_st, vmask,
    )
    return h_new, ext[valid_len : valid_len + 3], st_new


def _make_qwen4_router_shared_fn(hc: int, D: int, top_k: int, norm_topk: bool, eps: float) -> Callable:
    inv_hc = 1.0 / float(hc)

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        h: torch.Tensor,
        hc_norm: torch.Tensor,
        hcd_q: torch.Tensor, hcd_s: torch.Tensor,
        hcu_q: torch.Tensor, hcu_s: torch.Tensor,
        hci_q: torch.Tensor, hci_s: torch.Tensor,
        router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = h.shape[0]
        hn = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + eps) * (1.0 + hc_norm.reshape(1, hc, D).to(torch.float32))
        hn_flat_b = hn.reshape(T, hc * D).to(torch.bfloat16)
        t_hc = F.silu(_int8_mm(hn_flat_b, hcd_q, hcd_s) * inv_hc)
        u_hc = _int8_mm(t_hc.to(torch.bfloat16), hcu_q, hcu_s).reshape(T, hc, D)
        x_moe = torch.sum(torch.sigmoid(u_hc) * hn, dim=1) * inv_hc
        raw_moe = _int8_mm(hn_flat_b, hci_q, hci_s)

        xb = x_moe.to(torch.bfloat16)
        r_logits = torch.matmul(xb, router_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        probs = torch.softmax(r_logits, dim=-1)
        top_w, top_idx = torch.topk(probs, top_k, dim=-1)
        if norm_topk:
            top_w = top_w / (torch.sum(top_w, dim=-1, keepdim=True) + 1e-20)

        sh_act = F.silu(_int8_mm(xb, sh_gate_q, sh_gate_s)) * _int8_mm(xb, sh_up_q, sh_up_s)
        sh_y = _int8_mm(sh_act.to(torch.bfloat16), sh_down_q, sh_down_s)
        sg = (x_moe * sh_gate_w.to(torch.float32).unsqueeze(0)).sum(dim=-1)
        sh_out = sh_y * torch.sigmoid(sg).unsqueeze(-1)
        return x_moe, raw_moe, top_w, top_idx, sh_out

    return _fn


def qwen4_router_shared_fast(
    h: torch.Tensor, layer: Any, cfg: Any
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"q4_rsh_{cfg.hc_count}_{cfg.hidden_size}_{cfg.num_experts_per_tok}_{int(cfg.norm_topk_prob)}"
    fn = _get_compiled(
        key,
        _make_qwen4_router_shared_fn(cfg.hc_count, cfg.hidden_size, cfg.num_experts_per_tok, cfg.norm_topk_prob, cfg.rms_norm_eps),
        h.device,
    )
    hcm = layer.hc_mlp
    return fn(
        h, hcm.hc_norm,
        hcm.down.q, hcm.down.scale, hcm.up.q, hcm.up.scale, hcm.inject.q, hcm.inject.scale,
        layer.router_w,
        layer.sh_gate.q, layer.sh_gate.scale,
        layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale,
        layer.sh_gate_w,
    )


def _make_qwen4_hc_inject_fn(hc: int) -> Callable:
    inv_hc = 1.0 / float(hc)

    def _fn(h: torch.Tensor, routed: torch.Tensor, sh_out: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        wgt = 2.0 * torch.sigmoid(raw * inv_hc)
        return h + (routed + sh_out).unsqueeze(1) * wgt.unsqueeze(-1)

    return _fn


def qwen4_hc_inject_fast(
    h: torch.Tensor, routed: torch.Tensor, sh_out: torch.Tensor, raw: torch.Tensor, hc: int
) -> torch.Tensor:
    fn = _get_compiled(f"q4_hci_{hc}", _make_qwen4_hc_inject_fn(hc), h.device)
    return fn(h, routed, sh_out, raw)


def _make_qwen4_full_attn_pre_fn(
    hc: int, D: int, n_head: int, n_kv: int, hd: int, n_rot: int, theta: float,
    ix_h: int, ix_d: int, eps: float,
) -> Callable:
    inv_hc = 1.0 / float(hc)
    half = n_rot // 2

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _rms1p(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return v * torch.rsqrt(torch.mean(v * v, dim=-1, keepdim=True) + eps) * (1.0 + w.to(torch.float32))

    def _rope(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a = v[..., :half]
        b = v[..., half:n_rot]
        return torch.cat([a * cos - b * sin, a * sin + b * cos, v[..., n_rot:]], dim=-1)

    def _fn(
        h: torch.Tensor, hc_norm: torch.Tensor,
        hcd_q: torch.Tensor, hcd_s: torch.Tensor,
        hcu_q: torch.Tensor, hcu_s: torch.Tensor,
        hci_q: torch.Tensor, hci_s: torch.Tensor,
        qp_q: torch.Tensor, qp_s: torch.Tensor,
        kp_q: torch.Tensor, kp_s: torch.Tensor,
        vp_q: torch.Tensor, vp_s: torch.Tensor,
        q_norm: torch.Tensor, k_norm: torch.Tensor,
        ix_q: torch.Tensor, ix_s: torch.Tensor,
        ix_q_ln: torch.Tensor, ix_k_ln: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = h.shape[0]
        hn = _rms1p(h, hc_norm.reshape(1, hc, D))
        hn_flat_b = hn.reshape(T, hc * D).to(torch.bfloat16)
        t_hc = F.silu(_int8_mm(hn_flat_b, hcd_q, hcd_s) * inv_hc)
        u_hc = _int8_mm(t_hc.to(torch.bfloat16), hcu_q, hcu_s).reshape(T, hc, D)
        xb = (torch.sum(torch.sigmoid(u_hc) * hn, dim=1) * inv_hc).to(torch.bfloat16)
        raw = _int8_mm(hn_flat_b, hci_q, hci_s)

        qg = _int8_mm(xb, qp_q, qp_s).reshape(T, n_head, 2, hd)
        q_raw, gate_a = qg[:, :, 0, :], qg[:, :, 1, :]
        k_raw = _int8_mm(xb, kp_q, kp_s).reshape(T, n_kv, hd)
        v_raw = _int8_mm(xb, vp_q, vp_s).reshape(T, n_kv, hd)

        idx = torch.arange(0, n_rot, 2, dtype=torch.float32, device=h.device)
        freqs = 1.0 / (theta ** (idx / float(n_rot)))
        ang = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        cos = torch.cos(ang).unsqueeze(1)
        sin = torch.sin(ang).unsqueeze(1)

        q = _rope(_rms1p(q_raw, q_norm.reshape(1, 1, hd)), cos, sin)
        k = _rope(_rms1p(k_raw, k_norm.reshape(1, 1, hd)), cos, sin)

        ix_qk = _int8_mm(xb, ix_q, ix_s)
        ix_q_out = _rope(_rms1p(ix_qk[:, : ix_h * ix_d].reshape(T, ix_h, ix_d), ix_q_ln.reshape(1, 1, ix_d)), cos, sin)
        ix_k_out = _rope(_rms1p(ix_qk[:, ix_h * ix_d :].reshape(T, 1, ix_d), ix_k_ln.reshape(1, 1, ix_d)), cos, sin)[:, 0, :]
        return raw, q, k, v_raw, gate_a, ix_q_out, ix_k_out

    return _fn


def qwen4_full_attn_pre_fast(
    h: torch.Tensor, layer: Any, positions: torch.Tensor, cfg: Any
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"q4_fapre_{cfg.hc_count}_{cfg.hidden_size}_{cfg.num_attention_heads}_{cfg.num_key_value_heads}_{cfg.head_dim}_{cfg.n_rot}"
    fn = _get_compiled(
        key,
        _make_qwen4_full_attn_pre_fn(
            cfg.hc_count, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.n_rot, cfg.rope_theta, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rms_norm_eps,
        ),
        h.device,
    )
    hca = layer.hc_attn
    return fn(
        h, hca.hc_norm,
        hca.down.q, hca.down.scale, hca.up.q, hca.up.scale, hca.inject.q, hca.inject.scale,
        layer.q_proj.q, layer.q_proj.scale, layer.k_proj.q, layer.k_proj.scale, layer.v_proj.q, layer.v_proj.scale,
        layer.q_norm, layer.k_norm,
        layer.ix_qk_proj.q, layer.ix_qk_proj.scale, layer.ix_q_ln, layer.ix_k_ln,
        positions,
    )


def _make_qwen4_full_attn_post_fn(hc: int, n_head: int, hd: int) -> Callable:
    inv_hc = 1.0 / float(hc)

    def _fn(
        h: torch.Tensor, attn_out: torch.Tensor, gate_a: torch.Tensor, raw: torch.Tensor,
        o_q: torch.Tensor, o_s: torch.Tensor,
    ) -> torch.Tensor:
        T = attn_out.shape[0]
        gated = (attn_out * torch.sigmoid(gate_a)).reshape(T, n_head * hd).to(torch.bfloat16)
        y = torch.matmul(gated, o_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * o_s.to(torch.float32)
        wgt = 2.0 * torch.sigmoid(raw * inv_hc)
        return h + y.unsqueeze(1) * wgt.unsqueeze(-1)

    return _fn


def qwen4_full_attn_post_fast(
    h: torch.Tensor, attn_out: torch.Tensor, gate_a: torch.Tensor, raw: torch.Tensor, layer: Any, cfg: Any
) -> torch.Tensor:
    key = f"q4_fapost_{cfg.hc_count}_{cfg.num_attention_heads}_{cfg.head_dim}"
    fn = _get_compiled(key, _make_qwen4_full_attn_post_fn(cfg.hc_count, cfg.num_attention_heads, cfg.head_dim), h.device)
    return fn(h, attn_out, gate_a, raw, layer.o_proj.q, layer.o_proj.scale)


# ---------------------------------------------------------------------------
# 16. Whole-block compiled Ling-3.2-Air Kernels (KDA + MLA + Group Router)
# ---------------------------------------------------------------------------

def _make_ling32_kda_pre_fn(H: int, hd: int, kda_lb: float, eps: float) -> Callable:
    inv_sqrt_hd = 1.0 / math.sqrt(hd)

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _conv4(x: torch.Tensor, w: torch.Tensor, hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        ext = torch.cat([hist, x.to(torch.float32)], dim=0)
        y = (
            ext[0:T] * w[:, 0].unsqueeze(0)
            + ext[1 : T + 1] * w[:, 1].unsqueeze(0)
            + ext[2 : T + 2] * w[:, 2].unsqueeze(0)
            + ext[3 : T + 3] * w[:, 3].unsqueeze(0)
        )
        return F.silu(y), ext

    def _fn(
        x: torch.Tensor, in_ln: torch.Tensor,
        wq_q: torch.Tensor, wq_s: torch.Tensor,
        wk_q: torch.Tensor, wk_s: torch.Tensor,
        wv_q: torch.Tensor, wv_s: torch.Tensor,
        wf_q: torch.Tensor, wf_s: torch.Tensor,
        wg_q: torch.Tensor, wg_s: torch.Tensor,
        b_proj: torch.Tensor,
        qc_w: torch.Tensor, kc_w: torch.Tensor, vc_w: torch.Tensor,
        q_hist: torch.Tensor, k_hist: torch.Tensor, v_hist: torch.Tensor,
        A_log: torch.Tensor, dt_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        hb = (x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * in_ln.to(torch.float32)).to(torch.bfloat16)
        q_c, q_ext = _conv4(_int8_mm(hb, wq_q, wq_s), qc_w, q_hist)
        k_c, k_ext = _conv4(_int8_mm(hb, wk_q, wk_s), kc_w, k_hist)
        v_c, v_ext = _conv4(_int8_mm(hb, wv_q, wv_s), vc_w, v_hist)
        f_raw = _int8_mm(hb, wf_q, wf_s)
        g_raw = _int8_mm(hb, wg_q, wg_s)
        beta_raw = torch.matmul(hb, b_proj.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)

        q = q_c.reshape(T, H, hd)
        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + 1e-6) * inv_sqrt_hd
        k = k_c.reshape(T, H, hd)
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-6)
        v = v_c.reshape(T, H, hd)
        decay = torch.exp(kda_lb * torch.sigmoid(torch.exp(A_log).reshape(1, H, 1) * (f_raw.reshape(T, H, hd) + dt_bias.reshape(1, H, hd))))
        beta = torch.sigmoid(beta_raw)
        return q, k, v, decay, beta, g_raw, q_ext, k_ext, v_ext

    return _fn


def _make_ling32_kda_post_fn(H: int, hd: int, eps: float) -> Callable:
    def _fn(
        x: torch.Tensor, o: torch.Tensor, g_raw: torch.Tensor, o_norm: torch.Tensor,
        wo_q: torch.Tensor, wo_s: torch.Tensor,
    ) -> torch.Tensor:
        T = o.shape[0]
        o_n = o * torch.rsqrt(torch.mean(o * o, dim=-1, keepdim=True) + eps) * o_norm.reshape(1, 1, hd)
        y = (o_n * torch.sigmoid(g_raw.reshape(T, H, hd))).reshape(T, H * hd).to(torch.bfloat16)
        return x + torch.matmul(y, wo_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * wo_s.to(torch.float32)

    return _fn


def ling32_kda_block_fast(
    x: torch.Tensor, layer: Any, q_hist: torch.Tensor, k_hist: torch.Tensor, v_hist: torch.Tensor,
    S: torch.Tensor, cfg: Any, *, valid_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = layer.mods
    H, hd = cfg.n_heads, cfg.head_dim
    pre_fn = _get_compiled(
        f"l32_kda_pre_{H}_{hd}_{cfg.kda_lower_bound:.3g}_{cfg.rms_eps:.2g}",
        _make_ling32_kda_pre_fn(H, hd, cfg.kda_lower_bound, cfg.rms_eps),
        x.device,
    )
    q, k, v, decay, beta, g_raw, q_ext, k_ext, v_ext = pre_fn(
        x, layer.in_ln,
        m["q_proj"].q, m["q_proj"].scale, m["k_proj"].q, m["k_proj"].scale,
        m["v_proj"].q, m["v_proj"].scale, m["f_proj"].q, m["f_proj"].scale,
        m["g_proj"].q, m["g_proj"].scale, layer.get_buffer("b_proj"),
        layer.get_buffer("q_conv1d"), layer.get_buffer("k_conv1d"), layer.get_buffer("v_conv1d"),
        q_hist, k_hist, v_hist, layer.get_buffer("A_log"), layer.get_buffer("dt_bias"),
    )
    T = int(x.shape[0])
    if valid_len < T:
        vm = torch.arange(T, device=x.device) < valid_len
        decay = torch.where(vm[:, None, None], decay, torch.ones_like(decay))
        beta = torch.where(vm.unsqueeze(-1), beta, torch.zeros_like(beta))
    o, S_new = kda_recurrence_fast(q, k, v, decay, beta, S)
    post_fn = _get_compiled(f"l32_kda_post_{H}_{hd}_{cfg.rms_eps:.2g}", _make_ling32_kda_post_fn(H, hd, cfg.rms_eps), x.device)
    x_new = post_fn(x, o, g_raw, layer.get_buffer("o_norm"), m["o_proj"].q, m["o_proj"].scale)
    return (
        x_new,
        q_ext[valid_len : valid_len + 3],
        k_ext[valid_len : valid_len + 3],
        v_ext[valid_len : valid_len + 3],
        S_new,
    )


def _make_ling32_mla_pre_fn(H: int, nope: int, rope: int, kv_lora: int, theta: float, eps: float) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _rope(v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(0, rope, 2, dtype=torch.float32, device=v.device)
        freqs = 1.0 / (theta ** (idx / float(rope)))
        ang = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        cos, sin = torch.cos(ang), torch.sin(ang)
        if v.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        xe, xo = v[..., 0::2], v[..., 1::2]
        return torch.stack([xe * cos - xo * sin, xo * cos + xe * sin], dim=-1).reshape_as(v)

    def _fn(
        x: torch.Tensor, in_ln: torch.Tensor,
        qp_q: torch.Tensor, qp_s: torch.Tensor,
        kva_q: torch.Tensor, kva_s: torch.Tensor,
        kva_ln: torch.Tensor, wk_b: torch.Tensor, g_proj: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        hb = (x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * in_ln.to(torch.float32)).to(torch.bfloat16)
        q = _int8_mm(hb, qp_q, qp_s).reshape(T, H, nope + rope)
        q_abs = torch.einsum("thn,hnl->thl", q[:, :, :nope].to(torch.bfloat16), wk_b).to(torch.float32)
        q_rope = _rope(q[:, :, nope:], positions)
        kva = _int8_mm(hb, kva_q, kva_s)
        c_raw = kva[:, :kv_lora]
        c_kv = c_raw * torch.rsqrt(torch.mean(c_raw * c_raw, dim=-1, keepdim=True) + eps) * kva_ln.to(torch.float32)
        k_rope = _rope(kva[:, kv_lora:], positions)
        kv_row = torch.cat([c_kv, k_rope], dim=-1)
        gate_logit = torch.matmul(hb, g_proj.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        return q_abs, q_rope, kv_row, gate_logit

    return _fn


def _make_ling32_mla_post_fn(H: int, nope: int, rope: int, kv_lora: int, vhead: int) -> Callable:
    scale = 1.0 / math.sqrt(float(nope + rope))

    def _fn(
        x: torch.Tensor, q_abs: torch.Tensor, q_rope: torch.Tensor, gate_logit: torch.Tensor,
        kv_cache: torch.Tensor, wv_b: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        dn_q: torch.Tensor, dn_s: torch.Tensor,
    ) -> torch.Tensor:
        T = q_abs.shape[0]
        c_all = kv_cache[:, :kv_lora].to(torch.bfloat16)
        kr_all = kv_cache[:, kv_lora:].to(torch.bfloat16)
        scores = (
            torch.einsum("thl,sl->ths", q_abs.to(torch.bfloat16), c_all).to(torch.float32)
            + torch.einsum("thr,sr->ths", q_rope.to(torch.bfloat16), kr_all).to(torch.float32)
        ) * scale
        causal = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
        scores = torch.where(causal.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        probs = torch.softmax(scores, dim=-1)
        ctx_lat = torch.einsum("ths,sl->thl", probs.to(torch.bfloat16), c_all)
        attn_out = torch.einsum("thl,hvl->thv", ctx_lat, wv_b).to(torch.float32)
        gated = (attn_out * torch.sigmoid(gate_logit).unsqueeze(-1)).reshape(T, H * vhead).to(torch.bfloat16)
        return x + torch.matmul(gated, dn_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * dn_s.to(torch.float32)

    return _fn


def ling32_mla_pre_fast(
    x: torch.Tensor, layer: Any, positions: torch.Tensor, cfg: Any
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = layer.mods
    key = f"l32_mlapre_{cfg.n_heads}_{cfg.qk_nope_dim}_{cfg.qk_rope_dim}_{cfg.kv_lora_rank}_{cfg.rope_theta:.3g}"
    fn = _get_compiled(
        key,
        _make_ling32_mla_pre_fn(cfg.n_heads, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.kv_lora_rank, cfg.rope_theta, cfg.rms_eps),
        x.device,
    )
    return fn(
        x, layer.in_ln, m["q_proj"].q, m["q_proj"].scale, m["kv_a_proj"].q, m["kv_a_proj"].scale,
        layer.get_buffer("kva_ln"), layer.get_buffer("wk_b"), layer.get_buffer("g_proj"), positions,
    )


def ling32_mla_post_fast(
    x: torch.Tensor, q_abs: torch.Tensor, q_rope: torch.Tensor, gate_logit: torch.Tensor,
    kv_cache: torch.Tensor, positions: torch.Tensor, slot_ids: torch.Tensor, layer: Any, cfg: Any,
) -> torch.Tensor:
    m = layer.mods
    key = f"l32_mlapost_{cfg.n_heads}_{cfg.kv_lora_rank}_{cfg.v_head_dim}_{kv_cache.shape[0]}"
    fn = _get_compiled(
        key,
        _make_ling32_mla_post_fn(cfg.n_heads, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.kv_lora_rank, cfg.v_head_dim),
        x.device,
    )
    return fn(
        x, q_abs, q_rope, gate_logit, kv_cache, layer.get_buffer("wv_b"),
        positions, slot_ids, m["dense"].q, m["dense"].scale,
    )


def _make_ling32_router_shared_fn(
    n_experts: int, n_group: int, topk_group: int, top_k: int, routed_scale: float, sh_lim: float, eps: float
) -> Callable:
    E_g = n_experts // n_group

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        x: torch.Tensor, post_ln: torch.Tensor, gate_w: torch.Tensor, gate_bias: torch.Tensor,
        shg_q: torch.Tensor, shg_s: torch.Tensor,
        shu_q: torch.Tensor, shu_s: torch.Tensor,
        shd_q: torch.Tensor, shd_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        h2 = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * post_ln.to(torch.float32)
        h2b = h2.to(torch.bfloat16)
        r_logits = torch.matmul(h2b, gate_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        sig = torch.sigmoid(r_logits)
        sc = sig + gate_bias.unsqueeze(0)
        sc_g = sc.reshape(T, n_group, E_g)
        top2_g, _ = torch.topk(sc_g, 2, dim=-1)
        _, top_g = torch.topk(top2_g.sum(dim=-1), topk_group, dim=-1)
        g_mask = torch.zeros((T, n_group), dtype=torch.bool, device=x.device).scatter(1, top_g, True)
        e_mask = g_mask.unsqueeze(-1).expand(T, n_group, E_g).reshape(T, n_experts)
        sc_masked = torch.where(e_mask, sc, torch.full_like(sc, -1e30))
        _, top_idx = torch.topk(sc_masked, top_k, dim=-1)
        top_p = torch.gather(sig, -1, top_idx)
        top_w = top_p * (routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))

        sh_g = _int8_mm(h2b, shg_q, shg_s)
        sh_u = _int8_mm(h2b, shu_q, shu_s)
        if sh_lim > 0.0:
            sh_g = torch.clamp(sh_g, max=sh_lim)
            sh_u = torch.clamp(sh_u, min=-sh_lim, max=sh_lim)
        sh_out = _int8_mm((F.silu(sh_g) * sh_u).to(torch.bfloat16), shd_q, shd_s)
        return h2, top_idx, top_w, sh_out

    return _fn


def ling32_router_shared_fast(
    x: torch.Tensor, layer: Any, cfg: Any, *, sh_lim: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"l32_rsh_{cfg.n_experts}_{cfg.n_group}_{cfg.topk_group}_{cfg.top_k}_{sh_lim:.2g}"
    fn = _get_compiled(
        key,
        _make_ling32_router_shared_fn(cfg.n_experts, cfg.n_group, cfg.topk_group, cfg.top_k, cfg.routed_scale, sh_lim, cfg.rms_eps),
        x.device,
    )
    m = layer.mods
    return fn(
        x, layer.post_ln, layer.get_buffer("gate_w"), layer.get_buffer("gate_bias"),
        m["sh_gate"].q, m["sh_gate"].scale, m["sh_up"].q, m["sh_up"].scale, m["sh_down"].q, m["sh_down"].scale,
    )


# ---------------------------------------------------------------------------
# 17. Whole-block compiled Tencent Hy4-Flash Kernels (iHC + MLA + Router)
# ---------------------------------------------------------------------------

def _make_hy4_attn_pre_fn(
    hc: int, D: int, NH: int, qk_nope: int, qk_rope: int, kv_lora: int, theta: float,
    hc_mag: float, hc_eps: float, eps: float,
) -> Callable:
    qk_head = qk_nope + qk_rope

    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _rope(v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(0, qk_rope, 2, dtype=torch.float32, device=v.device)
        freqs = 1.0 / (theta ** (idx / float(qk_rope)))
        ang = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        cos, sin = torch.cos(ang), torch.sin(ang)
        if v.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        xe, xo = v[..., 0::2], v[..., 1::2]
        return torch.stack([xe * cos - xo * sin, xo * cos + xe * sin], dim=-1).reshape_as(v)

    def _fn(
        x: torch.Tensor, hc_fn: torch.Tensor, hc_sc: torch.Tensor, hc_base: torch.Tensor, in_ln: torch.Tensor,
        qa_q: torch.Tensor, qa_s: torch.Tensor, qa_ln: torch.Tensor,
        qb_q: torch.Tensor, qb_s: torch.Tensor,
        kva_q: torch.Tensor, kva_s: torch.Tensor, kva_ln: torch.Tensor,
        wk_b: torch.Tensor, lg_q: torch.Tensor, lg_s: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        xf = x.reshape(T, hc * D)
        fl = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
        mix = torch.matmul(fl, hc_fn.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        pre = torch.sigmoid(mix[:, :hc] * hc_sc[0] + hc_base[:hc].unsqueeze(0)) + hc_eps
        post_a = hc_mag * torch.sigmoid(mix[:, hc:] * hc_sc[1] + hc_base[hc:].unsqueeze(0)) + hc_eps
        cur_a = (pre.unsqueeze(-1) * x).sum(dim=1)
        cur_an_b = (cur_a * torch.rsqrt(torch.mean(cur_a * cur_a, dim=-1, keepdim=True) + eps) * in_ln.to(torch.float32)).to(torch.bfloat16)

        qr_raw = _int8_mm(cur_an_b, qa_q, qa_s)
        qr_b = (qr_raw * torch.rsqrt(torch.mean(qr_raw * qr_raw, dim=-1, keepdim=True) + eps) * qa_ln.to(torch.float32)).to(torch.bfloat16)
        q = _int8_mm(qr_b, qb_q, qb_s).reshape(T, NH, qk_head)
        q_abs = torch.einsum("thn,hnl->thl", q[:, :, :qk_nope].to(torch.bfloat16), wk_b).to(torch.float32)
        q_rope = _rope(q[:, :, qk_nope:], positions)

        kva = _int8_mm(cur_an_b, kva_q, kva_s)
        c_raw = kva[:, :kv_lora]
        c_kv = c_raw * torch.rsqrt(torch.mean(c_raw * c_raw, dim=-1, keepdim=True) + eps) * kva_ln.to(torch.float32)
        k_rope = _rope(kva[:, kv_lora:], positions)
        kv_row = torch.cat([c_kv, k_rope], dim=-1)
        gate = _int8_mm(cur_an_b, lg_q, lg_s)
        return post_a, q_abs, q_rope, kv_row, gate

    return _fn


def _make_hy4_attn_post_fn(
    NH: int, qk_head: int, kv_lora: int, v_head: int, is_swa: bool, eps: float
) -> Callable:
    scale = 1.0 / math.sqrt(float(qk_head))

    def _fn(
        x: torch.Tensor, post_a: torch.Tensor, q_abs: torch.Tensor, q_rope: torch.Tensor, gate: torch.Tensor,
        kv_cache: torch.Tensor, wv_b: torch.Tensor, sinks: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        wo_q: torch.Tensor, wo_s: torch.Tensor, post_proj_norm: torch.Tensor,
    ) -> torch.Tensor:
        T = q_abs.shape[0]
        cap = kv_cache.shape[0]
        c_all = kv_cache[:, :kv_lora].to(torch.bfloat16)
        kr_all = kv_cache[:, kv_lora:].to(torch.bfloat16)
        scores = (
            torch.einsum("thl,sl->ths", q_abs.to(torch.bfloat16), c_all).to(torch.float32)
            + torch.einsum("thr,sr->ths", q_rope.to(torch.bfloat16), kr_all).to(torch.float32)
        ) * scale
        if is_swa:
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            mask = (key_pos >= 0) & (dist < cap)
        else:
            mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
        scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        s_exp = sinks.reshape(1, NH, 1).expand(T, NH, 1)
        probs = torch.softmax(torch.cat([scores, s_exp], dim=-1), dim=-1)[..., :-1]
        ctx_lat = torch.einsum("ths,sl->thl", probs.to(torch.bfloat16), c_all)
        attn_out = torch.einsum("thl,hvl->thv", ctx_lat, wv_b).to(torch.float32).reshape(T, NH * v_head)
        gated = (attn_out * torch.sigmoid(gate[:, : NH * v_head])).to(torch.bfloat16)
        o = torch.matmul(gated, wo_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * wo_s.to(torch.float32)
        sub_a = o * torch.rsqrt(torch.mean(o * o, dim=-1, keepdim=True) + eps) * post_proj_norm.to(torch.float32)
        return x + sub_a.unsqueeze(1) * post_a.unsqueeze(-1)

    return _fn


def hy4_attn_pre_fast(
    x: torch.Tensor, layer: Any, positions: torch.Tensor, cfg: Any
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    NH = cfg.heads_swa if layer.is_swa else cfg.heads_sparse
    theta = cfg.theta_swa if layer.is_swa else cfg.theta_sparse
    m = layer.mods
    key = f"hy4_apre_{cfg.hc}_{cfg.hidden_size}_{NH}_{int(layer.is_swa)}"
    fn = _get_compiled(
        key,
        _make_hy4_attn_pre_fn(
            cfg.hc, cfg.hidden_size, NH, cfg.qk_nope, cfg.qk_rope, cfg.kv_lora, theta,
            cfg.hc_mag, cfg.hc_eps, cfg.rms_eps,
        ),
        x.device,
    )
    return fn(
        x, layer.get_buffer("hc_a_fn"), layer.get_buffer("hc_a_sc"), layer.get_buffer("hc_a_base"), layer.get_buffer("in_ln"),
        m["q_a_proj"].q, m["q_a_proj"].scale, layer.get_buffer("q_a_ln"),
        m["q_b_proj"].q, m["q_b_proj"].scale,
        m["kv_a_proj"].q, m["kv_a_proj"].scale, layer.get_buffer("kv_a_ln"),
        layer.get_buffer("wk_b"), m["linear_gate"].q, m["linear_gate"].scale,
        positions,
    )


def hy4_attn_post_fast(
    x: torch.Tensor, post_a: torch.Tensor, q_abs: torch.Tensor, q_rope: torch.Tensor, gate: torch.Tensor,
    kv_cache: torch.Tensor, positions: torch.Tensor, slot_ids: torch.Tensor, layer: Any, cfg: Any,
) -> torch.Tensor:
    NH = cfg.heads_swa if layer.is_swa else cfg.heads_sparse
    m = layer.mods
    key = f"hy4_apost_{NH}_{cfg.kv_lora}_{cfg.v_head}_{int(layer.is_swa)}_{kv_cache.shape[0]}"
    fn = _get_compiled(
        key,
        _make_hy4_attn_post_fn(NH, cfg.qk_head, cfg.kv_lora, cfg.v_head, layer.is_swa, cfg.rms_eps),
        x.device,
    )
    return fn(
        x, post_a, q_abs, q_rope, gate, kv_cache, layer.get_buffer("wv_b"), layer.get_buffer("sinks"),
        positions, slot_ids, m["o_proj"].q, m["o_proj"].scale, layer.get_buffer("post_proj_norm"),
    )


def _make_hy4_router_shared_fn(
    hc: int, D: int, top_k: int, routed_scale: float, hc_mag: float, hc_eps: float, eps: float
) -> Callable:
    def _int8_mm(x_b: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x_b, w_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * w_s.to(torch.float32)

    def _fn(
        x: torch.Tensor, hc_fn: torch.Tensor, hc_sc: torch.Tensor, hc_base: torch.Tensor, post_ln: torch.Tensor,
        gate_w: torch.Tensor, gate_bias: torch.Tensor,
        rd_q: torch.Tensor, rd_s: torch.Tensor,
        shg_q: torch.Tensor, shg_s: torch.Tensor,
        shu_q: torch.Tensor, shu_s: torch.Tensor,
        shd_q: torch.Tensor, shd_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = x.shape[0]
        xf = x.reshape(T, hc * D)
        fl = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
        mix = torch.matmul(fl, hc_fn.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        pre = torch.sigmoid(mix[:, :hc] * hc_sc[0] + hc_base[:hc].unsqueeze(0)) + hc_eps
        post_m = hc_mag * torch.sigmoid(mix[:, hc:] * hc_sc[1] + hc_base[hc:].unsqueeze(0)) + hc_eps
        cur_m = (pre.unsqueeze(-1) * x).sum(dim=1)
        cur_mn_b = (cur_m * torch.rsqrt(torch.mean(cur_m * cur_m, dim=-1, keepdim=True) + eps) * post_ln.to(torch.float32)).to(torch.bfloat16)

        r_logits = torch.matmul(cur_mn_b, gate_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        pr = torch.sigmoid(r_logits)
        sel = pr + gate_bias.unsqueeze(0)
        _, top_idx = torch.topk(sel, top_k, dim=-1)
        top_p = torch.gather(pr, -1, top_idx)
        top_w = top_p * (routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
        z = _int8_mm(cur_mn_b, rd_q, rd_s)
        sh_out = _int8_mm((F.silu(_int8_mm(cur_mn_b, shg_q, shg_s)) * _int8_mm(cur_mn_b, shu_q, shu_s)).to(torch.bfloat16), shd_q, shd_s)
        return post_m, top_idx, top_w, z, sh_out

    return _fn


def hy4_router_shared_fast(
    x: torch.Tensor, layer: Any, cfg: Any
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = layer.mods
    key = f"hy4_rsh_{cfg.hc}_{cfg.hidden_size}_{cfg.top_k}"
    fn = _get_compiled(
        key,
        _make_hy4_router_shared_fn(cfg.hc, cfg.hidden_size, cfg.top_k, cfg.routed_scale, cfg.hc_mag, cfg.hc_eps, cfg.rms_eps),
        x.device,
    )
    return fn(
        x, layer.get_buffer("hc_m_fn"), layer.get_buffer("hc_m_sc"), layer.get_buffer("hc_m_base"), layer.get_buffer("post_ln"),
        layer.get_buffer("gate_w"), layer.get_buffer("gate_bias"),
        m["routed_down"].q, m["routed_down"].scale,
        m["sh_gate"].q, m["sh_gate"].scale, m["sh_up"].q, m["sh_up"].scale, m["sh_down"].q, m["sh_down"].scale,
    )


def _make_hy4_moe_post_fn(eps: float) -> Callable:
    def _fn(
        x: torch.Tensor, post_m: torch.Tensor, z_out: torch.Tensor, sh_out: torch.Tensor,
        ru_q: torch.Tensor, ru_s: torch.Tensor, combine_norm: torch.Tensor,
    ) -> torch.Tensor:
        routed = torch.matmul(z_out.to(torch.bfloat16), ru_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * ru_s.to(torch.float32)
        tot = routed + sh_out
        sub_m = tot * torch.rsqrt(torch.mean(tot * tot, dim=-1, keepdim=True) + eps) * combine_norm.to(torch.float32)
        return x + sub_m.unsqueeze(1) * post_m.unsqueeze(-1)

    return _fn


def hy4_moe_post_fast(
    x: torch.Tensor, post_m: torch.Tensor, z_out: torch.Tensor, sh_out: torch.Tensor, layer: Any, cfg: Any
) -> torch.Tensor:
    m = layer.mods
    fn = _get_compiled(f"hy4_mpost_{cfg.rms_eps:.2g}", _make_hy4_moe_post_fn(cfg.rms_eps), x.device)
    return fn(x, post_m, z_out, sh_out, m["routed_up"].q, m["routed_up"].scale, layer.get_buffer("combine_norm"))


# ---------------------------------------------------------------------------
# 18. Generalized Mosaic TPU Pallas VMEM-Fused Col-Major INT4-g64 & OCP MXFP4 Kernels
#     (Serves Qwen3.6, Ornith-1.5, Qwen4, Qwen3.8, Gemma-4, Glimmer, Ling-3.2, Hy4, NemoChonk)
# ---------------------------------------------------------------------------

_PALLAS_INT4_G64_CACHE: Dict[str, Any] = {}
_PALLAS_MXFP4_CACHE: Dict[str, Any] = {}


def _get_int4_g64_colmajor_pallas_ops(
    layout: dict, activation: str = "silu", swiglu_limit: float = 0.0
) -> Optional[Dict[str, Any]]:
    """Build & cache double-buffered Mosaic TPU Pallas VMEM INT4-g64 ops via `torch.tpu.pallas.jax_op`."""
    if not layout.get("colmajor", False):
        return None
    m1_r, m1_c = int(layout["m1_rows"]), int(layout["m1_cols"])
    m2_r, m2_c = int(layout["m2_rows"]), int(layout["m2_cols"])
    C = int(layout["C"])
    with_sxd = bool(layout.get("with_inv_sxd", False))
    key = f"i4cm_{m1_r}_{m1_c}_{m2_r}_{m2_c}_{C}_{activation}_{swiglu_limit:.3g}_{int(with_sxd)}"
    if key in _PALLAS_INT4_G64_CACHE:
        return _PALLAS_INT4_G64_CACHE[key]
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        jax_op = torch.tpu.pallas.jax_op
    except Exception:
        _PALLAS_INT4_G64_CACHE[key] = None
        return None

    st1, st2 = int(layout["st1"]), int(layout["st2"])
    kw1, kw2 = int(layout["kw1"]), int(layout["kw2"])
    ks1, ks2 = int(layout["ks1"]), int(layout["ks2"])
    tw1, tw2 = int(layout["tw1"]), int(layout["tw2"])
    gu_p_r0, gu_s_r0, gu_s_nr = int(layout["gu_p_r0"]), int(layout["gu_s_r0"]), int(layout["gu_s_nr"])
    dn_p_r0, dn_s_r0, dn_s_nr = int(layout["dn_p_r0"]), int(layout["dn_s_r0"]), int(layout["dn_s_nr"])
    sxd_r0, sxd_nr = int(layout.get("sxd_r0", 0)), int(layout.get("sxd_nr", 0))
    I = m2_c
    D_in = m1_c
    D_out = m2_r
    use_gelu = activation == "gelu_tanh"
    lim_f = float(swiglu_limit)
    tag = f"{m1_r}_{m1_c}_{m2_r}_{m2_c}_{C}_{activation}_{int(round(lim_f * 100))}_{int(with_sxd)}"

    def _make_gemm(mat: str, B: int, load_sxd: bool = False):
        if mat == "gu":
            R_out, st, kw, ks, tw = m1_r, st1, kw1, ks1, tw1
            p_r0, s_r0, s_nr = gu_p_r0, gu_s_r0, gu_s_nr
        else:
            R_out, st, kw, ks, tw = m2_r, st2, kw2, ks2, tw2
            p_r0, s_r0, s_nr = dn_p_r0, dn_s_r0, dn_s_nr
        nkt = kw // tw
        n_s_rows = tw // 16
        n_grp = tw // 8

        if load_sxd:
            def _kernel_sxd(slots_smem, pool_hbm, x_ref, out_ref, sxd_out_ref, w_bufs, s_vmem, sxd_vmem, sem_w, sem_s, sem_sxd):
                ie = pl.program_id(0)
                slot = slots_smem[ie]
                s_copy = pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(s_r0, s_nr), :], s_vmem, sem_s)
                s_copy.start()
                sxd_copy = pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(sxd_r0, sxd_nr), :], sxd_vmem, sem_sxd)
                sxd_copy.start()
                pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(p_r0, tw), :], w_bufs.at[0], sem_w.at[0]).start()
                s_copy.wait()
                s_all = s_vmem[...]
                x_all = x_ref[0, :, :, :]

                for is_ in range(st):
                    acc = jnp.zeros((B, C), dtype=jnp.float32)
                    for ik in range(nkt):
                        step = is_ * nkt + ik
                        cur_b = step & 1
                        nxt_step = step + 1
                        if nxt_step < st * nkt:
                            nxt_is, nxt_ik = nxt_step // nkt, nxt_step % nkt
                            nxt_off = p_r0 + nxt_is * kw + nxt_ik * tw
                            nxt_b = nxt_step & 1
                            pltpu.make_async_copy(
                                pool_hbm.at[slot, pl.ds(nxt_off, tw), :], w_bufs.at[nxt_b], sem_w.at[nxt_b]
                            ).start()
                        cur_off = p_r0 + is_ * kw + ik * tw
                        pltpu.make_async_copy(
                            pool_hbm.at[slot, pl.ds(cur_off, tw), :], w_bufs.at[cur_b], sem_w.at[cur_b]
                        ).wait()
                        w_i32 = w_bufs[cur_b, :, :]
                        sr0 = is_ * ks + ik * n_s_rows
                        s_list = []
                        for r_i in range(n_s_rows):
                            row = s_all[sr0 + r_i : sr0 + r_i + 1, :]
                            s_lo = jax.lax.bitcast_convert_type((row & 0xFFFF) << 16, jnp.float32).astype(jnp.bfloat16)
                            s_hi = jax.lax.bitcast_convert_type(row & jnp.int32(-65536), jnp.float32).astype(jnp.bfloat16)
                            s_list.extend([s_lo, s_hi])
                        s_rep = jnp.broadcast_to(
                            jnp.concatenate(s_list, axis=0).reshape(n_grp, 1, C), (n_grp, 8, C)
                        ).reshape(tw, C)
                        x_blk = x_all[ik, :, :]
                        for b in range(8):
                            q = (((w_i32 >> (4 * b)) & 0xF).astype(jnp.bfloat16) - jnp.bfloat16(8.0)) * s_rep
                            acc = acc + jax.lax.dot_general(
                                x_blk[:, b * tw : (b + 1) * tw], q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                            )
                    out_ref[0, is_, :, :] = acc
                sxd_copy.wait()
                sxd_out_ref[0, :, :] = jax.lax.bitcast_convert_type(sxd_vmem[...], jnp.float32)

            def _run_sxd(pool, slots, x_bf16):
                E = slots.shape[0]
                x_t = x_bf16.reshape(E, B, nkt, tw, 8).transpose(0, 2, 1, 4, 3).reshape(E, nkt, B, 8 * tw)
                out, sxd_raw = pl.pallas_call(
                    _kernel_sxd,
                    out_shape=(
                        jax.ShapeDtypeStruct((E, st, B, C), jnp.float32),
                        jax.ShapeDtypeStruct((E, sxd_nr, C), jnp.float32),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        grid=(E,),
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec((1, nkt, B, 8 * tw), lambda ie, sl: (ie, 0, 0, 0)),
                        ],
                        out_specs=(
                            pl.BlockSpec((1, st, B, C), lambda ie, sl: (ie, 0, 0, 0)),
                            pl.BlockSpec((1, sxd_nr, C), lambda ie, sl: (ie, 0, 0)),
                        ),
                        scratch_shapes=[
                            pltpu.VMEM((2, tw, C), jnp.int32),
                            pltpu.VMEM((s_nr, C), jnp.int32),
                            pltpu.VMEM((sxd_nr, C), jnp.int32),
                            pltpu.SemaphoreType.DMA((2,)),
                            pltpu.SemaphoreType.DMA,
                            pltpu.SemaphoreType.DMA,
                        ],
                    ),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(slots, pool, x_t)
                return out.transpose(0, 2, 1, 3).reshape(E, B, R_out), sxd_raw.reshape(E, sxd_nr * C)[:, :I]

            return _run_sxd

        def _kernel(slots_smem, pool_hbm, x_ref, out_ref, w_bufs, s_vmem, sem_w, sem_s):
            ie = pl.program_id(0)
            slot = slots_smem[ie]
            s_copy = pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(s_r0, s_nr), :], s_vmem, sem_s)
            s_copy.start()
            pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(p_r0, tw), :], w_bufs.at[0], sem_w.at[0]).start()
            s_copy.wait()
            s_all = s_vmem[...]
            x_all = x_ref[0, :, :, :]

            for is_ in range(st):
                acc = jnp.zeros((B, C), dtype=jnp.float32)
                for ik in range(nkt):
                    step = is_ * nkt + ik
                    cur_b = step & 1
                    nxt_step = step + 1
                    if nxt_step < st * nkt:
                        nxt_is, nxt_ik = nxt_step // nkt, nxt_step % nkt
                        nxt_off = p_r0 + nxt_is * kw + nxt_ik * tw
                        nxt_b = nxt_step & 1
                        pltpu.make_async_copy(
                            pool_hbm.at[slot, pl.ds(nxt_off, tw), :], w_bufs.at[nxt_b], sem_w.at[nxt_b]
                        ).start()
                    cur_off = p_r0 + is_ * kw + ik * tw
                    pltpu.make_async_copy(
                        pool_hbm.at[slot, pl.ds(cur_off, tw), :], w_bufs.at[cur_b], sem_w.at[cur_b]
                    ).wait()
                    w_i32 = w_bufs[cur_b, :, :]
                    sr0 = is_ * ks + ik * n_s_rows
                    s_list = []
                    for r_i in range(n_s_rows):
                        row = s_all[sr0 + r_i : sr0 + r_i + 1, :]
                        s_lo = jax.lax.bitcast_convert_type((row & 0xFFFF) << 16, jnp.float32).astype(jnp.bfloat16)
                        s_hi = jax.lax.bitcast_convert_type(row & jnp.int32(-65536), jnp.float32).astype(jnp.bfloat16)
                        s_list.extend([s_lo, s_hi])
                    s_rep = jnp.broadcast_to(
                        jnp.concatenate(s_list, axis=0).reshape(n_grp, 1, C), (n_grp, 8, C)
                    ).reshape(tw, C)
                    x_blk = x_all[ik, :, :]
                    for b in range(8):
                        q = (((w_i32 >> (4 * b)) & 0xF).astype(jnp.bfloat16) - jnp.bfloat16(8.0)) * s_rep
                        acc = acc + jax.lax.dot_general(
                            x_blk[:, b * tw : (b + 1) * tw], q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                        )
                out_ref[0, is_, :, :] = acc

        def _run(pool, slots, x_bf16):
            E = slots.shape[0]
            x_t = x_bf16.reshape(E, B, nkt, tw, 8).transpose(0, 2, 1, 4, 3).reshape(E, nkt, B, 8 * tw)
            out = pl.pallas_call(
                _kernel,
                out_shape=jax.ShapeDtypeStruct((E, st, B, C), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(E,),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec((1, nkt, B, 8 * tw), lambda ie, sl: (ie, 0, 0, 0)),
                    ],
                    out_specs=pl.BlockSpec((1, st, B, C), lambda ie, sl: (ie, 0, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((2, tw, C), jnp.int32),
                        pltpu.VMEM((s_nr, C), jnp.int32),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA,
                    ],
                ),
                compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            )(slots, pool, x_t)
            return out.transpose(0, 2, 1, 3).reshape(E, B, R_out)

        return _run

    def _act(gu):
        g, u = gu[:, :, :I], gu[:, :, I:]
        if lim_f > 0.0:
            g = jnp.minimum(g, lim_f)
            u = jnp.clip(u, -lim_f, lim_f)
        if use_gelu:
            return jax.nn.gelu(g, approximate=True) * u
        return jax.nn.silu(g) * u

    gu8 = _make_gemm("gu", 8, load_sxd=with_sxd)
    dn8 = _make_gemm("dn", 8, load_sxd=False)

    def _dec_impl(p, sl, x, w):
        K = sl.shape[0]
        x8 = jnp.broadcast_to(x.astype(jnp.bfloat16)[None, None, :], (K, 8, D_in))
        if with_sxd:
            gu, inv_sxd = gu8(p, sl, x8)
            a = _act(gu) * inv_sxd[:, None, :]
        else:
            a = _act(gu8(p, sl, x8))
        dn = dn8(p, sl, a.astype(jnp.bfloat16))[:, 0, :]
        return jnp.sum(dn * w.astype(jnp.float32)[:, None], axis=0)

    def _dec_add_impl(p, sl, x, w, res, sh):
        y = _dec_impl(p, sl, x, w)
        return res.astype(jnp.float32) + sh.astype(jnp.float32) + y[None, :]

    def _pf_impl(p, sl, xb):
        if with_sxd:
            gu, inv_sxd = gu8(p, sl, xb)
            a = _act(gu) * inv_sxd[:, None, :]
        else:
            a = _act(gu8(p, sl, xb))
        return dn8(p, sl, a.astype(jnp.bfloat16))

    _dec_impl.__annotations__ = {"p": jax.Array, "sl": jax.Array, "x": jax.Array, "w": jax.Array, "return": jax.Array}
    _dec_add_impl.__annotations__ = {
        "p": jax.Array, "sl": jax.Array, "x": jax.Array, "w": jax.Array,
        "res": jax.Array, "sh": jax.Array, "return": jax.Array,
    }
    _pf_impl.__annotations__ = {"p": jax.Array, "sl": jax.Array, "xb": jax.Array, "return": jax.Array}

    dense_ops: Dict[int, Any] = {}

    def _get_dense_op(B: int):
        if B not in dense_ops:
            gu_b = gu8 if B == 8 else _make_gemm("gu", B, load_sxd=with_sxd)
            dn_b = dn8 if B == 8 else _make_gemm("dn", B, load_sxd=False)

            def _dense_b(p, sl, x_in):
                S = sl.shape[0]
                x_b = jnp.broadcast_to(x_in.astype(jnp.bfloat16)[None, :, :], (S, B, D_in))
                if with_sxd:
                    gu, inv_sxd = gu_b(p, sl, x_b)
                    a = _act(gu) * inv_sxd[:, None, :]
                else:
                    a = _act(gu_b(p, sl, x_b))
                return jnp.sum(dn_b(p, sl, a.astype(jnp.bfloat16)), axis=0)

            _dense_b.__annotations__ = {"p": jax.Array, "sl": jax.Array, "x_in": jax.Array, "return": jax.Array}
            dense_ops[B] = jax_op(f"siphon::i4cm_dense_{tag}_b{B}", _dense_b)
        return dense_ops[B]

    ops = {
        "dec": jax_op(f"siphon::i4cm_dec_{tag}", _dec_impl),
        "dec_add": jax_op(f"siphon::i4cm_dec_add_{tag}", _dec_add_impl),
        "pf": jax_op(f"siphon::i4cm_pf_{tag}", _pf_impl),
        "get_dense": _get_dense_op,
    }
    _PALLAS_INT4_G64_CACHE[key] = ops
    return ops


def eval_int4_g64_colmajor_decode_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    *,
    activation: str = "silu",
    swiglu_limit: float = 0.0,
) -> Optional[torch.Tensor]:
    """Mosaic TPU Pallas VMEM-fused col-major INT4-g64 MoE decode (~0.07 ms / 8 experts)."""
    if hbm_pool.device.type != "tpu":
        return None
    ops = _get_int4_g64_colmajor_pallas_ops(layout, activation, swiglu_limit)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=hbm_pool.device)
    )
    return ops["dec"](
        hbm_pool, idx_t,
        x_b if x_b.dtype == torch.float32 else x_b.to(torch.float32),
        top_w_f if top_w_f.dtype == torch.float32 else top_w_f.to(torch.float32),
    )


def eval_int4_g64_colmajor_decode_and_add_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    residual: torch.Tensor,
    shared_out: torch.Tensor,
    layout: dict,
    *,
    activation: str = "silu",
    swiglu_limit: float = 0.0,
) -> Optional[torch.Tensor]:
    """Fused Pallas VMEM INT4-g64 MoE decode + `residual + shared_out`."""
    if hbm_pool.device.type != "tpu":
        return None
    ops = _get_int4_g64_colmajor_pallas_ops(layout, activation, swiglu_limit)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=hbm_pool.device)
    )
    return ops["dec_add"](
        hbm_pool, idx_t,
        x_b if x_b.dtype == torch.float32 else x_b.to(torch.float32),
        top_w_f if top_w_f.dtype == torch.float32 else top_w_f.to(torch.float32),
        residual if residual.dtype == torch.float32 else residual.to(torch.float32),
        shared_out if shared_out.dtype == torch.float32 else shared_out.to(torch.float32),
    )


def eval_int4_g64_colmajor_prefill_pallas(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    *,
    activation: str = "silu",
    swiglu_limit: float = 0.0,
) -> Optional[torch.Tensor]:
    """Batched 8-token-bin Mosaic TPU Pallas VMEM-fused INT4-g64 MoE prefill."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    ops = _get_int4_g64_colmajor_pallas_ops(layout, activation, swiglu_limit)
    if ops is None:
        return None
    T, D_in = int(x_moe.shape[0]), int(x_moe.shape[1])
    D_out = int(layout["m2_rows"])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    if not by_slot:
        return torch.zeros((T, D_out), dtype=torch.float32, device=dev)

    top_w_np = top_w.to(torch.float32).cpu().numpy()
    B = 8
    bin_sids: List[int] = []
    bin_toks: List[int] = []
    bin_ws: List[float] = []
    for sid, pairs in by_slot.items():
        for i0 in range(0, len(pairs), B):
            sub = pairs[i0 : i0 + B]
            bin_sids.append(sid)
            for t_i, k_i in sub:
                bin_toks.append(t_i)
                bin_ws.append(float(top_w_np[t_i, k_i]))
            if len(sub) < B:
                pad_n = B - len(sub)
                bin_toks.extend([0] * pad_n)
                bin_ws.extend([0.0] * pad_n)

    P_real = len(bin_sids)
    P_pad = _bucket_ink2_bins(P_real)
    if P_pad > P_real:
        pad_b = P_pad - P_real
        bin_sids.extend([bin_sids[0]] * pad_b)
        bin_toks.extend([0] * (pad_b * B))
        bin_ws.extend([0.0] * (pad_b * B))

    sids_t = torch.tensor(bin_sids, dtype=torch.int32, device=dev)
    toks_t = torch.tensor(bin_toks, dtype=torch.long, device=dev)
    ws_t = torch.tensor(bin_ws, dtype=torch.float32, device=dev)
    x_bins = x_bf16.index_select(0, toks_t).reshape(P_pad, B, D_in)
    ye_bins = ops["pf"](hbm_pool, sids_t, x_bins)  # [P_pad, B, D_out] f32
    out = torch.zeros((T, D_out), dtype=torch.float32, device=dev)
    out.index_add_(0, toks_t, ye_bins.reshape(P_pad * B, D_out) * ws_t.unsqueeze(-1))
    return out


def eval_int4_g64_colmajor_dense_slabs_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    h_ffn: torch.Tensor,
    layout: dict,
    *,
    activation: str = "silu",
) -> Optional[torch.Tensor]:
    """Single-load Mosaic TPU Pallas VMEM INT4-g64 dense-slab FFN (Gemma-4-31B & Muse-Glimmer-30B)."""
    dev = h_ffn.device
    if dev.type != "tpu":
        return None
    ops = _get_int4_g64_colmajor_pallas_ops(layout, activation, 0.0)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=dev)
    )
    T, D = int(h_ffn.shape[0]), int(h_ffn.shape[1])
    x_b = h_ffn.to(torch.bfloat16)

    def _run_chunk(xc: torch.Tensor) -> torch.Tensor:
        tc = int(xc.shape[0])
        b_pad = 8 if tc <= 8 else 64
        if tc < b_pad:
            pad = torch.zeros((b_pad - tc, D), dtype=torch.bfloat16, device=dev)
            xc = torch.cat([xc, pad], dim=0)
        y = ops["get_dense"](b_pad)(hbm_pool, idx_t, xc)
        return y[:tc] if tc < b_pad else y

    if T <= 64:
        return _run_chunk(x_b)
    parts = [_run_chunk(x_b[t0 : t0 + 64]) for t0 in range(0, T, 64)]
    return torch.cat(parts, dim=0)


def _get_mxfp4_colmajor_pallas_ops(layout: dict, clamp_scale: float = 16.0) -> Optional[Dict[str, Any]]:
    """Build & cache double-buffered Mosaic TPU Pallas VMEM OCP MXFP4 ops (Mistral-5 NemoChonk-Nano)."""
    if not layout.get("colmajor", False):
        return None
    m1_r, m1_c = int(layout["m1_rows"]), int(layout["m1_cols"])
    m2_r, m2_c = int(layout["m2_rows"]), int(layout["m2_cols"])
    C = int(layout["C"])
    key = f"mx4cm_{m1_r}_{m1_c}_{m2_r}_{m2_c}_{C}_{clamp_scale:.3g}"
    if key in _PALLAS_MXFP4_CACHE:
        return _PALLAS_MXFP4_CACHE[key]
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        jax_op = torch.tpu.pallas.jax_op
    except Exception:
        _PALLAS_MXFP4_CACHE[key] = None
        return None

    st1, st2 = int(layout["st1"]), int(layout["st2"])
    kw1, kw2 = int(layout["kw1"]), int(layout["kw2"])
    ks1, ks2 = int(layout["ks1"]), int(layout["ks2"])
    tw1, tw2 = int(layout["tw1"]), int(layout["tw2"])
    w1_p_r0, w1_s_r0, w1_s_nr = int(layout["w1_p_r0"]), int(layout["w1_s_r0"]), int(layout["w1_s_nr"])
    w2_p_r0, w2_s_r0, w2_s_nr = int(layout["w2_p_r0"]), int(layout["w2_s_r0"]), int(layout["w2_s_nr"])
    cs_f = float(clamp_scale)
    tag = f"{m1_r}_{m1_c}_{m2_r}_{m2_c}_{C}_{int(round(cs_f * 100))}"

    def _e2m1(n):
        sign_bits = (n & 8) << 28
        mag = n & 7
        norm_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
        mag_bits = jnp.where(mag < 2, mag * 0x3F000000, norm_bits)
        return jax.lax.bitcast_convert_type(sign_bits | mag_bits, jnp.float32).astype(jnp.bfloat16)

    def _ue8m0(e):
        valid = (e > 0) & (e < 255)
        return jax.lax.bitcast_convert_type(jnp.where(valid, e << 23, 0), jnp.float32).astype(jnp.bfloat16)

    def _make_gemm(mat: str, B: int):
        if mat == "w1":
            R_out, st, kw, ks, tw = m1_r, st1, kw1, ks1, tw1
            p_r0, s_r0, s_nr = w1_p_r0, w1_s_r0, w1_s_nr
        else:
            R_out, st, kw, ks, tw = m2_r, st2, kw2, ks2, tw2
            p_r0, s_r0, s_nr = w2_p_r0, w2_s_r0, w2_s_nr
        nkt = kw // tw
        n_s_rows = tw // 16
        n_grp = tw // 4

        def _kernel(slots_smem, pool_hbm, x_ref, out_ref, w_bufs, s_vmem, sem_w, sem_s):
            ie = pl.program_id(0)
            slot = slots_smem[ie]
            sc = pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(s_r0, s_nr), :], s_vmem, sem_s)
            sc.start()
            pltpu.make_async_copy(pool_hbm.at[slot, pl.ds(p_r0, tw), :], w_bufs.at[0], sem_w.at[0]).start()
            sc.wait()
            s_all = s_vmem[...]
            x_all = x_ref[0, :, :, :]

            for is_ in range(st):
                acc = jnp.zeros((B, C), dtype=jnp.float32)
                for ik in range(nkt):
                    step = is_ * nkt + ik
                    cur_b = step & 1
                    nxt_step = step + 1
                    if nxt_step < st * nkt:
                        nxt_is, nxt_ik = nxt_step // nkt, nxt_step % nkt
                        nxt_off = p_r0 + nxt_is * kw + nxt_ik * tw
                        nxt_b = nxt_step & 1
                        pltpu.make_async_copy(
                            pool_hbm.at[slot, pl.ds(nxt_off, tw), :], w_bufs.at[nxt_b], sem_w.at[nxt_b]
                        ).start()
                    cur_off = p_r0 + is_ * kw + ik * tw
                    pltpu.make_async_copy(
                        pool_hbm.at[slot, pl.ds(cur_off, tw), :], w_bufs.at[cur_b], sem_w.at[cur_b]
                    ).wait()
                    w_i32 = w_bufs[cur_b, :, :]
                    sr0 = is_ * ks + ik * n_s_rows
                    s_parts = []
                    for r_i in range(n_s_rows):
                        row = s_all[sr0 + r_i : sr0 + r_i + 1, :]
                        for j in range(4):
                            s_parts.append(_ue8m0((row >> (8 * j)) & 0xFF))
                    s_rep = jnp.broadcast_to(
                        jnp.concatenate(s_parts, axis=0).reshape(n_grp, 1, C), (n_grp, 4, C)
                    ).reshape(tw, C)
                    x_blk = x_all[ik, :, :]
                    for b in range(8):
                        q = _e2m1((w_i32 >> (4 * b)) & 0xF) * s_rep
                        acc = acc + jax.lax.dot_general(
                            x_blk[:, b * tw : (b + 1) * tw], q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                        )
                out_ref[0, is_, :, :] = acc

        def _run(pool, slots, x_bf16):
            E = slots.shape[0]
            x_t = x_bf16.reshape(E, B, nkt, tw, 8).transpose(0, 2, 1, 4, 3).reshape(E, nkt, B, 8 * tw)
            out = pl.pallas_call(
                _kernel,
                out_shape=jax.ShapeDtypeStruct((E, st, B, C), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(E,),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec((1, nkt, B, 8 * tw), lambda ie, sl: (ie, 0, 0, 0)),
                    ],
                    out_specs=pl.BlockSpec((1, st, B, C), lambda ie, sl: (ie, 0, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((2, tw, C), jnp.int32),
                        pltpu.VMEM((s_nr, C), jnp.int32),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA,
                    ],
                ),
                compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            )(slots, pool, x_t)
            return out.transpose(0, 2, 1, 3).reshape(E, B, R_out)

        return _run

    w1_op = _make_gemm("w1", 8)
    w2_op = _make_gemm("w2", 8)

    def _dec_impl(p, sl, x, w):
        K = sl.shape[0]
        x8 = jnp.broadcast_to(x.astype(jnp.bfloat16)[None, None, :], (K, 8, m1_c))
        h = w1_op(p, sl, x8)
        c = cs_f * jnp.tanh(jnp.maximum(h, 0.0) / cs_f)
        a = (c * c).astype(jnp.bfloat16)
        dn = w2_op(p, sl, a)[:, 0, :]
        return jnp.sum(dn * w.astype(jnp.float32)[:, None], axis=0)

    def _pf_impl(p, sl, xb):
        h = w1_op(p, sl, xb)
        c = cs_f * jnp.tanh(jnp.maximum(h, 0.0) / cs_f)
        return w2_op(p, sl, (c * c).astype(jnp.bfloat16))

    _dec_impl.__annotations__ = {"p": jax.Array, "sl": jax.Array, "x": jax.Array, "w": jax.Array, "return": jax.Array}
    _pf_impl.__annotations__ = {"p": jax.Array, "sl": jax.Array, "xb": jax.Array, "return": jax.Array}
    ops = {
        "dec": jax_op(f"siphon::mx4cm_dec_{tag}", _dec_impl),
        "pf": jax_op(f"siphon::mx4cm_pf_{tag}", _pf_impl),
    }
    _PALLAS_MXFP4_CACHE[key] = ops
    return ops


def eval_mxfp4_colmajor_decode_pallas(
    hbm_pool: torch.Tensor,
    slot_ids: Sequence[int] | torch.Tensor,
    x_b: torch.Tensor,
    top_w_f: torch.Tensor,
    layout: dict,
    clamp_scale: float = 16.0,
) -> Optional[torch.Tensor]:
    """Mosaic TPU Pallas VMEM-fused col-major OCP MXFP4 MoE decode (~0.31 ms / 10 experts)."""
    if hbm_pool.device.type != "tpu":
        return None
    ops = _get_mxfp4_colmajor_pallas_ops(layout, clamp_scale)
    if ops is None:
        return None
    idx_t = (
        slot_ids.to(torch.int32)
        if isinstance(slot_ids, torch.Tensor)
        else torch.tensor(list(slot_ids), dtype=torch.int32, device=hbm_pool.device)
    )
    return ops["dec"](
        hbm_pool, idx_t,
        x_b if x_b.dtype == torch.float32 else x_b.to(torch.float32),
        top_w_f if top_w_f.dtype == torch.float32 else top_w_f.to(torch.float32),
    )


def eval_mxfp4_colmajor_prefill_pallas(
    hbm_pool: torch.Tensor,
    x_moe: torch.Tensor,
    slot_mat: List[List[int]],
    top_w: torch.Tensor,
    layout: dict,
    clamp_scale: float = 16.0,
) -> Optional[torch.Tensor]:
    """Batched 8-token-bin Mosaic TPU Pallas VMEM-fused OCP MXFP4 MoE prefill."""
    dev = x_moe.device
    if dev.type != "tpu":
        return None
    ops = _get_mxfp4_colmajor_pallas_ops(layout, clamp_scale)
    if ops is None:
        return None
    T, L_in = int(x_moe.shape[0]), int(x_moe.shape[1])
    L_out = int(layout["m2_rows"])
    x_bf16 = x_moe.to(torch.bfloat16)

    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for t in range(T):
        for k, sid in enumerate(slot_mat[t]):
            by_slot.setdefault(int(sid), []).append((t, k))
    if not by_slot:
        return torch.zeros((T, L_out), dtype=torch.float32, device=dev)

    top_w_np = top_w.to(torch.float32).cpu().numpy()
    B = 8
    bin_sids: List[int] = []
    bin_toks: List[int] = []
    bin_ws: List[float] = []
    for sid, pairs in by_slot.items():
        for i0 in range(0, len(pairs), B):
            sub = pairs[i0 : i0 + B]
            bin_sids.append(sid)
            for t_i, k_i in sub:
                bin_toks.append(t_i)
                bin_ws.append(float(top_w_np[t_i, k_i]))
            if len(sub) < B:
                pad_n = B - len(sub)
                bin_toks.extend([0] * pad_n)
                bin_ws.extend([0.0] * pad_n)

    P_real = len(bin_sids)
    P_pad = _bucket_ink2_bins(P_real)
    if P_pad > P_real:
        pad_b = P_pad - P_real
        bin_sids.extend([bin_sids[0]] * pad_b)
        bin_toks.extend([0] * (pad_b * B))
        bin_ws.extend([0.0] * (pad_b * B))

    sids_t = torch.tensor(bin_sids, dtype=torch.int32, device=dev)
    toks_t = torch.tensor(bin_toks, dtype=torch.long, device=dev)
    ws_t = torch.tensor(bin_ws, dtype=torch.float32, device=dev)
    x_bins = x_bf16.index_select(0, toks_t).reshape(P_pad, B, L_in)
    ye_bins = ops["pf"](hbm_pool, sids_t, x_bins)
    out = torch.zeros((T, L_out), dtype=torch.float32, device=dev)
    out.index_add_(0, toks_t, ye_bins.reshape(P_pad * B, L_out) * ws_t.unsqueeze(-1))
    return out


# ---------------------------------------------------------------------------
# 19. Custom TPU Agent Suite Pallas VMEM GEMV (INT8 & INT4-g64) +
#     Whole-Layer Zero-D2H-Sync Pinned Decode for Qwen3.6 / Ornith-1.5
# ---------------------------------------------------------------------------

_PALLAS_I8_GEMV_CACHE: Dict[str, Any] = {}
_PALLAS_I4_GEMV_CACHE: Dict[str, Any] = {}


def pallas_int8_colmajor_pad_out(out_dim: int) -> int:
    """Pad output dimension so Pallas VMEM INT8 GEMV uses wide C_o=2048 tiles (~580 GB/s on v5e)."""
    align = 2048 if out_dim >= 2048 else 128
    return ((out_dim + align - 1) // align) * align


def _get_pallas_int8_colmajor_gemv_op(out_dim: int, out_pad: int, in_dim: int) -> Optional[Any]:
    key = f"i8cm_gemv_{out_dim}_{out_pad}_{in_dim}"
    if key in _PALLAS_I8_GEMV_CACHE:
        return _PALLAS_I8_GEMV_CACHE[key]
    if in_dim % 128 != 0 or out_pad % 128 != 0:
        _PALLAS_I8_GEMV_CACHE[key] = None
        return None
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        jax_op = torch.tpu.pallas.jax_op
    except Exception:
        _PALLAS_I8_GEMV_CACHE[key] = None
        return None

    C_o = next((c for c in (2048, 1024, 512, 256, 128) if out_pad % c == 0), 128)
    C_k = next((c for c in (1024, 512, 256, 128) if in_dim % c == 0 and c * C_o <= 2 * 1024 * 1024), 128)
    n_o = out_pad // C_o
    n_k = in_dim // C_k

    def _kernel(x_ref, w_ref, out_ref, acc_ref):
        ik = pl.program_id(1)

        @pl.when(ik == 0)
        def _zero():
            acc_ref[...] = jnp.zeros((8, C_o), dtype=jnp.float32)

        w_bf16 = w_ref[...].astype(jnp.bfloat16)
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            x_ref[...], w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when(ik == n_k - 1)
        def _store():
            out_ref[...] = acc_ref[...]

    def _impl(x_f32, w_cm_i8, w_scale):
        x8 = jnp.broadcast_to(x_f32.astype(jnp.bfloat16)[None, :], (8, in_dim))
        y8 = pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct((8, out_pad), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(n_o, n_k),
                in_specs=[
                    pl.BlockSpec((8, C_k), lambda io, ik: (0, ik)),
                    pl.BlockSpec((C_k, C_o), lambda io, ik: (ik, io)),
                ],
                out_specs=pl.BlockSpec((8, C_o), lambda io, ik: (0, io)),
                scratch_shapes=[pltpu.VMEM((8, C_o), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(x8, w_cm_i8)
        return (y8[0, :out_dim] * w_scale.astype(jnp.float32))[None, :]

    _impl.__annotations__ = {"x_f32": jax.Array, "w_cm_i8": jax.Array, "w_scale": jax.Array, "return": jax.Array}
    op = jax_op(f"siphon::{key}", _impl)
    _PALLAS_I8_GEMV_CACHE[key] = op
    return op


def pallas_int8_colmajor_gemv_fast(
    x: torch.Tensor, w_cm_i8: torch.Tensor, w_scale: torch.Tensor, out_dim: int
) -> Optional[torch.Tensor]:
    """Custom Mosaic TPU Pallas VMEM INT8 GEMV for T=1 decode (`lm_head` at ~580 GB/s, 2.8x faster)."""
    if x.device.type != "tpu" or int(x.shape[0]) != 1:
        return None
    in_dim, out_pad = int(w_cm_i8.shape[0]), int(w_cm_i8.shape[1])
    op = _get_pallas_int8_colmajor_gemv_op(out_dim, out_pad, in_dim)
    if op is None:
        return None
    return op(x[0].to(torch.float32), w_cm_i8, w_scale.to(torch.float32))


def _get_pallas_int4_g64_colmajor_gemv_op(out_dim: int, in_dim: int, ks_pad: int) -> Optional[Any]:
    key = f"i4g64cm_gemv_{out_dim}_{in_dim}_{ks_pad}"
    if key in _PALLAS_I4_GEMV_CACHE:
        return _PALLAS_I4_GEMV_CACHE[key]
    if out_dim % 128 != 0 or in_dim % 128 != 0:
        _PALLAS_I4_GEMV_CACHE[key] = None
        return None
    kw = in_dim // 8
    if kw % 16 != 0:
        _PALLAS_I4_GEMV_CACHE[key] = None
        return None
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        jax_op = torch.tpu.pallas.jax_op
    except Exception:
        _PALLAS_I4_GEMV_CACHE[key] = None
        return None

    C_o = next((c for c in (2048, 1024, 768, 512, 256, 128) if out_dim % c == 0), 128)
    tw = next(
        (c for c in (256, 128, 112, 96, 64, 48, 32, 16) if kw % c == 0 and c * C_o * 4 <= 2 * 1024 * 1024),
        16,
    )
    n_o = out_dim // C_o
    nkt = kw // tw
    n_s_rows = tw // 16
    n_grp = tw // 8

    def _kernel(p_hbm, s_vmem_in, x_ref, out_ref, w_bufs, sem_w):
        io = pl.program_id(0)
        s_all = s_vmem_in[...]
        x_all = x_ref[...]
        pltpu.make_async_copy(p_hbm.at[pl.ds(0, tw), pl.ds(io * C_o, C_o)], w_bufs.at[0], sem_w.at[0]).start()
        acc = jnp.zeros((8, C_o), dtype=jnp.float32)
        for ik in range(nkt):
            cur_b = ik & 1
            if ik + 1 < nkt:
                nxt_b = (ik + 1) & 1
                pltpu.make_async_copy(
                    p_hbm.at[pl.ds((ik + 1) * tw, tw), pl.ds(io * C_o, C_o)], w_bufs.at[nxt_b], sem_w.at[nxt_b]
                ).start()
            pltpu.make_async_copy(
                p_hbm.at[pl.ds(ik * tw, tw), pl.ds(io * C_o, C_o)], w_bufs.at[cur_b], sem_w.at[cur_b]
            ).wait()
            w_i32 = w_bufs[cur_b, :, :]
            sr0 = ik * n_s_rows
            s_list = []
            for r_i in range(n_s_rows):
                row = s_all[sr0 + r_i : sr0 + r_i + 1, :]
                s_lo = jax.lax.bitcast_convert_type((row & 0xFFFF) << 16, jnp.float32).astype(jnp.bfloat16)
                s_hi = jax.lax.bitcast_convert_type(row & jnp.int32(-65536), jnp.float32).astype(jnp.bfloat16)
                s_list.extend([s_lo, s_hi])
            s_rep = jnp.broadcast_to(
                jnp.concatenate(s_list, axis=0).reshape(n_grp, 1, C_o), (n_grp, 8, C_o)
            ).reshape(tw, C_o)
            x_blk = x_all[ik, :, :]
            for b in range(8):
                q = (((w_i32 >> (4 * b)) & 0xF).astype(jnp.bfloat16) - jnp.bfloat16(8.0)) * s_rep
                acc = acc + jax.lax.dot_general(
                    x_blk[:, b * tw : (b + 1) * tw], q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
        out_ref[...] = acc

    def _impl(x_f32, p_cm, s_cm):
        x_t = jnp.broadcast_to(x_f32.astype(jnp.bfloat16)[None, :], (8, in_dim))
        x_t = x_t.reshape(8, nkt, tw, 8).transpose(1, 0, 3, 2).reshape(nkt, 8, 8 * tw)
        y8 = pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct((8, out_dim), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(n_o,),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec((ks_pad, C_o), lambda io: (0, io)),
                    pl.BlockSpec((nkt, 8, 8 * tw), lambda io: (0, 0, 0)),
                ],
                out_specs=pl.BlockSpec((8, C_o), lambda io: (0, io)),
                scratch_shapes=[
                    pltpu.VMEM((2, tw, C_o), jnp.int32),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(p_cm, s_cm, x_t)
        return y8[0:1]

    _impl.__annotations__ = {"x_f32": jax.Array, "p_cm": jax.Array, "s_cm": jax.Array, "return": jax.Array}
    op = jax_op(f"siphon::{key}", _impl)
    _PALLAS_I4_GEMV_CACHE[key] = op
    return op


def pallas_int4_g64_colmajor_gemv_fast(
    x: torch.Tensor, p_cm: torch.Tensor, s_cm: torch.Tensor, out_dim: int, in_dim: int
) -> Optional[torch.Tensor]:
    """Custom Mosaic TPU Pallas VMEM col-major INT4-g64 GEMV (Gemma-4 lm_head 3.0x faster, wq/wo 1.3-1.7x)."""
    if x.device.type != "tpu" or int(x.shape[0]) != 1:
        return None
    op = _get_pallas_int4_g64_colmajor_gemv_op(out_dim, in_dim, int(s_cm.shape[0]))
    if op is None:
        return None
    return op(x[0].to(torch.float32), p_cm, s_cm)


def _make_qwen36_gdn_to_router_fn(hk: int, hv: int, S: int, top_k: int, eps: float, is_decode: bool) -> Callable:
    gdn_fn = _make_qwen36_gdn_block_fn(hk, hv, S, eps, is_decode)
    rsh_fn = _make_qwen36_router_shared_fn(top_k, eps)

    def _fn(
        x: torch.Tensor, attn_norm: torch.Tensor,
        qkv_q: torch.Tensor, qkv_s: torch.Tensor,
        z_q: torch.Tensor, z_s: torch.Tensor,
        w_alpha: torch.Tensor, w_beta: torch.Tensor,
        conv1d: torch.Tensor, dt_bias: torch.Tensor, ssm_a: torch.Tensor, ssm_norm: torch.Tensor,
        out_q: torch.Tensor, out_s: torch.Tensor,
        conv_hist: torch.Tensor, gdn_st: torch.Tensor, vmask: torch.Tensor,
        post_attn_norm: torch.Tensor, router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ):
        x_mid, ext, st_new = gdn_fn(
            x, attn_norm, qkv_q, qkv_s, z_q, z_s, w_alpha, w_beta,
            conv1d, dt_bias, ssm_a, ssm_norm, out_q, out_s, conv_hist, gdn_st, vmask,
        )
        h2, top_w, top_idx, sh_out = rsh_fn(
            x_mid, post_attn_norm, router_w,
            sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        return x_mid, ext, st_new, h2, top_w, top_idx, sh_out

    return _fn


def qwen36_gdn_to_router_fast(
    x: torch.Tensor, layer: Any, conv_hist: torch.Tensor, gdn_st: torch.Tensor,
    *, hk: int, hv: int, S: int, top_k: int, eps: float, valid_len: int,
):
    """Fused single-graph Qwen3.6/Ornith GDN + Router + Shared Expert (cuts PJRT launches in half)."""
    T = int(x.shape[0])
    dev = x.device
    is_decode = T == 1
    key = f"q36_gdn_rtr_{hk}_{hv}_{S}_{top_k}_{eps:.2g}_{int(is_decode)}"
    fn = _get_compiled(key, _make_qwen36_gdn_to_router_fn(hk, hv, S, top_k, eps, is_decode), dev)
    vmask = (
        (torch.arange(T, device=dev) < valid_len).unsqueeze(-1)
        if valid_len < T
        else torch.ones((T, 1), dtype=torch.bool, device=dev)
    )
    x_mid, ext, st_new, h2, top_w, top_idx, sh_out = fn(
        x, layer.attn_norm,
        layer.in_proj_qkv.q, layer.in_proj_qkv.scale,
        layer.in_proj_z.q, layer.in_proj_z.scale,
        layer.w_alpha, layer.w_beta, layer.conv1d, layer.dt_bias, layer.ssm_a, layer.ssm_norm,
        layer.out_proj.q, layer.out_proj.scale,
        conv_hist, gdn_st, vmask,
        layer.post_attn_norm, layer.router_w,
        layer.sh_gate.q, layer.sh_gate.scale,
        layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale,
        layer.sh_gate_w,
    )
    return x_mid, ext[valid_len : valid_len + 3], st_new, h2, top_w, top_idx, sh_out


def _make_qwen36_gdn_pinned_decode_fn(
    hk: int, hv: int, S: int, top_k: int, eps: float, dec_add_op: Callable
) -> Callable:
    base_fn = _make_qwen36_gdn_to_router_fn(hk, hv, S, top_k, eps, True)

    def _fn(
        x: torch.Tensor, attn_norm: torch.Tensor,
        qkv_q: torch.Tensor, qkv_s: torch.Tensor,
        z_q: torch.Tensor, z_s: torch.Tensor,
        w_alpha: torch.Tensor, w_beta: torch.Tensor,
        conv1d: torch.Tensor, dt_bias: torch.Tensor, ssm_a: torch.Tensor, ssm_norm: torch.Tensor,
        out_q: torch.Tensor, out_s: torch.Tensor,
        conv_hist: torch.Tensor, gdn_st: torch.Tensor, vmask: torch.Tensor,
        post_attn_norm: torch.Tensor, router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
        hbm_pool: torch.Tensor, base_off: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_mid, ext, st_new, h2, top_w, top_idx, sh_out = base_fn(
            x, attn_norm, qkv_q, qkv_s, z_q, z_s, w_alpha, w_beta,
            conv1d, dt_bias, ssm_a, ssm_norm, out_q, out_s, conv_hist, gdn_st, vmask,
            post_attn_norm, router_w, sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        slots = base_off + top_idx[0].to(torch.int32)
        x_new = dec_add_op(hbm_pool, slots, h2[0], top_w[0], x_mid, sh_out)
        return x_new, ext[1:4], st_new

    return _fn


def qwen36_gdn_pinned_decode_fast(
    x: torch.Tensor, layer: Any, conv_hist: torch.Tensor, gdn_st: torch.Tensor,
    hbm_pool: torch.Tensor, base_off: torch.Tensor, layout: dict,
    *, hk: int, hv: int, S: int, top_k: int, eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-D2H-sync single-graph whole-layer GDN + Router + Shared + Pallas MoE decode."""
    ops = _get_int4_g64_colmajor_pallas_ops(layout, "silu", 0.0)
    if ops is None:
        return None
    dev = x.device
    C = int(layout["C"])
    key = f"q36_gdn_pin_{hk}_{hv}_{S}_{top_k}_{C}_{int(layout['m1_rows'])}_{int(layout['m2_rows'])}"
    fn = _get_compiled(key, _make_qwen36_gdn_pinned_decode_fn(hk, hv, S, top_k, eps, ops["dec_add"]), dev)
    vmask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    return fn(
        x, layer.attn_norm,
        layer.in_proj_qkv.q, layer.in_proj_qkv.scale,
        layer.in_proj_z.q, layer.in_proj_z.scale,
        layer.w_alpha, layer.w_beta, layer.conv1d, layer.dt_bias, layer.ssm_a, layer.ssm_norm,
        layer.out_proj.q, layer.out_proj.scale,
        conv_hist, gdn_st, vmask,
        layer.post_attn_norm, layer.router_w,
        layer.sh_gate.q, layer.sh_gate.scale,
        layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale,
        layer.sh_gate_w,
        hbm_pool, base_off,
    )


def _make_qwen36_full_post_to_router_fn(n_head: int, n_kv: int, hd: int, top_k: int, eps: float) -> Callable:
    sdpa_fn = _make_sdpa_gqa_cached_fn(n_head, n_kv, hd, False, 1.0 / math.sqrt(hd))
    rsh_fn = _make_qwen36_router_shared_fn(top_k, eps)

    def _fn(
        x: torch.Tensor, q: torch.Tensor, gate_a: torch.Tensor,
        k_cache: torch.Tensor, v_cache: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        o_q: torch.Tensor, o_s: torch.Tensor,
        post_attn_norm: torch.Tensor, router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ):
        T = q.shape[0]
        attn_out = sdpa_fn(q, k_cache, v_cache, positions, slot_ids).reshape(T, n_head, hd)
        gated = (attn_out * torch.sigmoid(gate_a)).reshape(T, -1).to(torch.bfloat16)
        x_mid = x + torch.matmul(gated, o_q.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * o_s.to(torch.float32)
        h2, top_w, top_idx, sh_out = rsh_fn(
            x_mid, post_attn_norm, router_w,
            sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        return x_mid, h2, top_w, top_idx, sh_out

    return _fn


def qwen36_full_post_to_router_fast(
    x: torch.Tensor, q: torch.Tensor, gate_a: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, positions: torch.Tensor, slot_ids: torch.Tensor,
    layer: Any, *, n_head: int, n_kv: int, hd: int, top_k: int, eps: float,
):
    """Fused single-graph Qwen3.6/Ornith SDPA + out_proj + Router + Shared Expert."""
    key = f"q36_fa_post_rtr_{n_head}_{n_kv}_{hd}_{top_k}_{k_cache.shape[0]}_{eps:.2g}"
    fn = _get_compiled(key, _make_qwen36_full_post_to_router_fn(n_head, n_kv, hd, top_k, eps), x.device)
    return fn(
        x, q, gate_a, k_cache, v_cache, positions, slot_ids,
        layer.o_proj.q, layer.o_proj.scale,
        layer.post_attn_norm, layer.router_w,
        layer.sh_gate.q, layer.sh_gate.scale,
        layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale,
        layer.sh_gate_w,
    )


def _make_qwen36_full_post_pinned_decode_fn(
    n_head: int, n_kv: int, hd: int, top_k: int, eps: float, dec_add_op: Callable
) -> Callable:
    base_fn = _make_qwen36_full_post_to_router_fn(n_head, n_kv, hd, top_k, eps)

    def _fn(
        x: torch.Tensor, q: torch.Tensor, gate_a: torch.Tensor,
        k_cache: torch.Tensor, v_cache: torch.Tensor,
        positions: torch.Tensor, slot_ids: torch.Tensor,
        o_q: torch.Tensor, o_s: torch.Tensor,
        post_attn_norm: torch.Tensor, router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
        hbm_pool: torch.Tensor, base_off: torch.Tensor,
    ) -> torch.Tensor:
        x_mid, h2, top_w, top_idx, sh_out = base_fn(
            x, q, gate_a, k_cache, v_cache, positions, slot_ids, o_q, o_s,
            post_attn_norm, router_w, sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        slots = base_off + top_idx[0].to(torch.int32)
        return dec_add_op(hbm_pool, slots, h2[0], top_w[0], x_mid, sh_out)

    return _fn


def qwen36_full_post_pinned_decode_fast(
    x: torch.Tensor, q: torch.Tensor, gate_a: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, positions: torch.Tensor, slot_ids: torch.Tensor,
    layer: Any, hbm_pool: torch.Tensor, base_off: torch.Tensor, layout: dict,
    *, n_head: int, n_kv: int, hd: int, top_k: int, eps: float,
) -> Optional[torch.Tensor]:
    """Zero-D2H-sync single-graph SDPA + out_proj + Router + Shared + Pallas MoE decode."""
    ops = _get_int4_g64_colmajor_pallas_ops(layout, "silu", 0.0)
    if ops is None:
        return None
    C = int(layout["C"])
    key = f"q36_fa_pin_{n_head}_{n_kv}_{hd}_{top_k}_{k_cache.shape[0]}_{C}_{int(layout['m1_rows'])}"
    fn = _get_compiled(key, _make_qwen36_full_post_pinned_decode_fn(n_head, n_kv, hd, top_k, eps, ops["dec_add"]), x.device)
    return fn(
        x, q, gate_a, k_cache, v_cache, positions, slot_ids,
        layer.o_proj.q, layer.o_proj.scale,
        layer.post_attn_norm, layer.router_w,
        layer.sh_gate.q, layer.sh_gate.scale,
        layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale,
        layer.sh_gate_w,
        hbm_pool, base_off,
    )


def _make_qwen4_gdn_to_router_fn(
    hc: int, D: int, hk: int, hv: int, S: int, modulo_heads: bool, top_k: int, norm_topk: bool, eps: float, is_decode: bool
) -> Callable:
    gdn_fn = _make_qwen4_gdn_block_fn(hc, D, hk, hv, S, modulo_heads, eps, is_decode)
    rsh_fn = _make_qwen4_router_shared_fn(hc, D, top_k, norm_topk, eps)

    def _fn(
        h: torch.Tensor,
        hca_norm: torch.Tensor, hca_d_q: torch.Tensor, hca_d_s: torch.Tensor,
        hca_u_q: torch.Tensor, hca_u_s: torch.Tensor, hca_i_q: torch.Tensor, hca_i_s: torch.Tensor,
        qkv_q: torch.Tensor, qkv_s: torch.Tensor, z_q: torch.Tensor, z_s: torch.Tensor,
        w_a: torch.Tensor, w_b: torch.Tensor, conv1d: torch.Tensor, A_log: torch.Tensor,
        dt_bias: torch.Tensor, gdn_norm: torch.Tensor, out_q: torch.Tensor, out_s: torch.Tensor,
        conv_hist: torch.Tensor, gdn_st: torch.Tensor, vmask: torch.Tensor,
        hcm_norm: torch.Tensor, hcm_d_q: torch.Tensor, hcm_d_s: torch.Tensor,
        hcm_u_q: torch.Tensor, hcm_u_s: torch.Tensor, hcm_i_q: torch.Tensor, hcm_i_s: torch.Tensor,
        router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ):
        h_mid, ext, st_new = gdn_fn(
            h, hca_norm, hca_d_q, hca_d_s, hca_u_q, hca_u_s, hca_i_q, hca_i_s,
            qkv_q, qkv_s, z_q, z_s, w_a, w_b, conv1d, A_log, dt_bias, gdn_norm, out_q, out_s,
            conv_hist, gdn_st, vmask,
        )
        x_moe, raw_moe, top_w, top_idx, sh_out = rsh_fn(
            h_mid, hcm_norm, hcm_d_q, hcm_d_s, hcm_u_q, hcm_u_s, hcm_i_q, hcm_i_s,
            router_w, sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        return h_mid, ext, st_new, x_moe, raw_moe, top_w, top_idx, sh_out

    return _fn


def qwen4_gdn_to_router_fast(
    h: torch.Tensor, layer: Any, conv_hist: torch.Tensor, gdn_st: torch.Tensor, cfg: Any, *, valid_len: int
):
    """Fused single-graph Qwen4/Qwen3.8 HC+GDN + HC+Router+Shared."""
    T = int(h.shape[0])
    dev = h.device
    is_decode = T == 1
    hk, hv, S = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    key = f"q4_gdn_rtr_{cfg.hc_count}_{cfg.hidden_size}_{hk}_{hv}_{S}_{cfg.num_experts_per_tok}_{int(cfg.gdn_modulo_heads)}_{int(is_decode)}"
    fn = _get_compiled(
        key,
        _make_qwen4_gdn_to_router_fn(
            cfg.hc_count, cfg.hidden_size, hk, hv, S, cfg.gdn_modulo_heads,
            cfg.num_experts_per_tok, cfg.norm_topk_prob, cfg.rms_norm_eps, is_decode,
        ),
        dev,
    )
    vmask = (torch.arange(T, device=dev) < valid_len).unsqueeze(-1) if valid_len < T else torch.ones((T, 1), dtype=torch.bool, device=dev)
    hca, hcm = layer.hc_attn, layer.hc_mlp
    h_mid, ext, st_new, x_moe, raw_moe, top_w, top_idx, sh_out = fn(
        h, hca.hc_norm, hca.down.q, hca.down.scale, hca.up.q, hca.up.scale, hca.inject.q, hca.inject.scale,
        layer.in_proj_qkv.q, layer.in_proj_qkv.scale, layer.in_proj_z.q, layer.in_proj_z.scale,
        layer.in_proj_a, layer.in_proj_b, layer.conv1d, layer.A_log, layer.dt_bias, layer.gdn_norm,
        layer.out_proj.q, layer.out_proj.scale, conv_hist, gdn_st, vmask,
        hcm.hc_norm, hcm.down.q, hcm.down.scale, hcm.up.q, hcm.up.scale, hcm.inject.q, hcm.inject.scale,
        layer.router_w, layer.sh_gate.q, layer.sh_gate.scale, layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale, layer.sh_gate_w,
    )
    return h_mid, ext[valid_len : valid_len + 3], st_new, x_moe, raw_moe, top_w, top_idx, sh_out


def _make_qwen4_gdn_pinned_decode_fn(
    hc: int, D: int, hk: int, hv: int, S: int, modulo_heads: bool, top_k: int, norm_topk: bool, eps: float, dec_op: Callable
) -> Callable:
    base_fn = _make_qwen4_gdn_to_router_fn(hc, D, hk, hv, S, modulo_heads, top_k, norm_topk, eps, True)
    inv_hc = 1.0 / float(hc)

    def _fn(
        h: torch.Tensor,
        hca_norm: torch.Tensor, hca_d_q: torch.Tensor, hca_d_s: torch.Tensor,
        hca_u_q: torch.Tensor, hca_u_s: torch.Tensor, hca_i_q: torch.Tensor, hca_i_s: torch.Tensor,
        qkv_q: torch.Tensor, qkv_s: torch.Tensor, z_q: torch.Tensor, z_s: torch.Tensor,
        w_a: torch.Tensor, w_b: torch.Tensor, conv1d: torch.Tensor, A_log: torch.Tensor,
        dt_bias: torch.Tensor, gdn_norm: torch.Tensor, out_q: torch.Tensor, out_s: torch.Tensor,
        conv_hist: torch.Tensor, gdn_st: torch.Tensor, vmask: torch.Tensor,
        hcm_norm: torch.Tensor, hcm_d_q: torch.Tensor, hcm_d_s: torch.Tensor,
        hcm_u_q: torch.Tensor, hcm_u_s: torch.Tensor, hcm_i_q: torch.Tensor, hcm_i_s: torch.Tensor,
        router_w: torch.Tensor,
        sh_gate_q: torch.Tensor, sh_gate_s: torch.Tensor,
        sh_up_q: torch.Tensor, sh_up_s: torch.Tensor,
        sh_down_q: torch.Tensor, sh_down_s: torch.Tensor,
        sh_gate_w: torch.Tensor,
        hbm_pool: torch.Tensor, base_off: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_mid, ext, st_new, x_moe, raw_moe, top_w, top_idx, sh_out = base_fn(
            h, hca_norm, hca_d_q, hca_d_s, hca_u_q, hca_u_s, hca_i_q, hca_i_s,
            qkv_q, qkv_s, z_q, z_s, w_a, w_b, conv1d, A_log, dt_bias, gdn_norm, out_q, out_s,
            conv_hist, gdn_st, vmask,
            hcm_norm, hcm_d_q, hcm_d_s, hcm_u_q, hcm_u_s, hcm_i_q, hcm_i_s,
            router_w, sh_gate_q, sh_gate_s, sh_up_q, sh_up_s, sh_down_q, sh_down_s, sh_gate_w,
        )
        slots = base_off + top_idx[0].to(torch.int32)
        routed = dec_op(hbm_pool, slots, x_moe[0], top_w[0]).unsqueeze(0)
        wgt = 2.0 * torch.sigmoid(raw_moe * inv_hc)
        h_new = h_mid + (routed + sh_out).unsqueeze(1) * wgt.unsqueeze(-1)
        return h_new, ext[1:4], st_new

    return _fn


def qwen4_gdn_pinned_decode_fast(
    h: torch.Tensor, layer: Any, conv_hist: torch.Tensor, gdn_st: torch.Tensor,
    hbm_pool: torch.Tensor, base_off: torch.Tensor, layout: dict, cfg: Any,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-D2H-sync single-graph whole-layer Qwen4 HC+GDN + HC+Router+Shared + Pallas MoE + HC inject."""
    ops = _get_int4_g64_colmajor_pallas_ops(layout, "silu", 0.0)
    if ops is None:
        return None
    dev = h.device
    hk, hv, S = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    C = int(layout["C"])
    key = f"q4_gdn_pin_{cfg.hc_count}_{cfg.hidden_size}_{hk}_{hv}_{S}_{cfg.num_experts_per_tok}_{C}_{int(cfg.gdn_modulo_heads)}"
    fn = _get_compiled(
        key,
        _make_qwen4_gdn_pinned_decode_fn(
            cfg.hc_count, cfg.hidden_size, hk, hv, S, cfg.gdn_modulo_heads,
            cfg.num_experts_per_tok, cfg.norm_topk_prob, cfg.rms_norm_eps, ops["dec"],
        ),
        dev,
    )
    vmask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    hca, hcm = layer.hc_attn, layer.hc_mlp
    return fn(
        h, hca.hc_norm, hca.down.q, hca.down.scale, hca.up.q, hca.up.scale, hca.inject.q, hca.inject.scale,
        layer.in_proj_qkv.q, layer.in_proj_qkv.scale, layer.in_proj_z.q, layer.in_proj_z.scale,
        layer.in_proj_a, layer.in_proj_b, layer.conv1d, layer.A_log, layer.dt_bias, layer.gdn_norm,
        layer.out_proj.q, layer.out_proj.scale, conv_hist, gdn_st, vmask,
        hcm.hc_norm, hcm.down.q, hcm.down.scale, hcm.up.q, hcm.up.scale, hcm.inject.q, hcm.inject.scale,
        layer.router_w, layer.sh_gate.q, layer.sh_gate.scale, layer.sh_up.q, layer.sh_up.scale,
        layer.sh_down.q, layer.sh_down.scale, layer.sh_gate_w,
        hbm_pool, base_off,
    )




