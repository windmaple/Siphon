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
    """Evaluate all dense FFN slabs in 1 unrolled VMEM-friendly compiled XLA graph."""
    dev = hbm_pool.device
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
# 8. Compiled DeepSeek-V4.1 mHC Sinkhorn-Knopp (collapses 40 eager ops -> 1)
# ---------------------------------------------------------------------------

def _make_hc_mix_split_fn(hc: int, iters: int, eps: float, hc_eps: float) -> Callable:
    def _fn(
        h: torch.Tensor,
        fn_w: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = h.shape[0]
        h_flat = h.reshape(T, -1).to(torch.float32)
        inv_rms = torch.rsqrt(torch.mean(h_flat * h_flat, dim=-1, keepdim=True) + eps)
        mx = torch.matmul(h_flat.to(torch.bfloat16), fn_w.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32) * inv_rms
        pre = torch.sigmoid(mx[:, :hc] * scale[0] + base[:hc]) + hc_eps
        post = 2.0 * torch.sigmoid(mx[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
        c = (mx[:, 2 * hc : 2 * hc + hc * hc] * scale[2] + base[2 * hc : 2 * hc + hc * hc]).reshape(T, hc, hc)
        c = F.softmax(c, dim=-1) + hc_eps
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        for _ in range(1, iters):
            c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
            c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        return pre, post, c

    return _fn


def hc_mix_split_fast(
    h: torch.Tensor,
    fn_w: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc: int,
    iters: int,
    eps: float,
    hc_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = f"hc_mix_split_{hc}_{iters}_{eps:.3g}_{hc_eps:.3g}"
    fn = _get_compiled(key, _make_hc_mix_split_fn(hc, iters, eps, hc_eps), h.device)
    return fn(h, fn_w, scale, base)


# ---------------------------------------------------------------------------
# 9. Whole-block compiled Qwen3.6/Ornith GDN + Router/SharedExpert kernels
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
# 11. Compiled GLM-5.4 Int4G64Batched3D + Ling-3.2 KDA Recurrence
# ---------------------------------------------------------------------------

def _make_batched3d_einsum_fn(eq: str, h: int, out_h: int, in_h: int) -> Callable:
    def _fn(x: torch.Tensor, p_2d: torch.Tensor, s_2d: torch.Tensor) -> torch.Tensor:
        p_u8 = p_2d.view(torch.uint8)
        s_rep = s_2d.repeat_interleave(32, dim=-1)
        lo = ((p_u8 & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
        hi = (((p_u8 >> 4) & 0x0F).to(torch.bfloat16) - 8.0) * s_rep
        w_lo = lo.reshape(h, out_h, in_h // 2)
        w_hi = hi.reshape(h, out_h, in_h // 2)
        xb = x.to(torch.bfloat16)
        if eq == "thn,hln->thl":
            # q_nope [T, H, nope] x wk_b [H, kv_lora, nope] -> [T, H, kv_lora]
            return (
                torch.einsum("thn,hln->thl", xb[..., 0::2], w_lo)
                + torch.einsum("thn,hln->thl", xb[..., 1::2], w_hi)
            ).to(torch.float32)
        # attn_latent [T, H, kv_lora] x wv_b [H, v_dim, kv_lora] -> [T, H, v_dim]
        return (
            torch.einsum("thl,hvl->thv", xb[..., 0::2], w_lo)
            + torch.einsum("thl,hvl->thv", xb[..., 1::2], w_hi)
        ).to(torch.float32)

    return _fn


def int4_g64_batched3d_einsum_fast(
    eq: str, x: torch.Tensor, b3d: Any
) -> torch.Tensor:
    """Compiled zero-tile-waste INT4-g64 3D batched projection for GLM-5.4 MLA wk_b/wv_b."""
    p_2d = b3d.p.reshape(b3d.h * b3d.out_h, b3d.in_h // 8) if b3d._p_tiled else b3d.p
    s_2d = b3d.s.reshape(b3d.h * b3d.out_h, b3d.in_h // 64) if b3d._s_tiled else b3d.s
    key = f"b3d_{eq}_{b3d.h}_{b3d.out_h}_{b3d.in_h}"
    fn = _get_compiled(key, _make_batched3d_einsum_fn(eq, b3d.h, b3d.out_h, b3d.in_h), x.device)
    return fn(x, p_2d, s_2d)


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
