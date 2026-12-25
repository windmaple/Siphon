"""GLM-5.4 (754B / ~42B active, 78 physical -> 106 effective Loop Transformer, MLA + DSA IndexShare, 256x top-8 MoE) on TorchTPU + tpu-sync.

GLM-5.4 (`zai-org/GLM-5.4`, GGUF `glm-loop` architecture):
  - 78 physical layers executed as 106 effective layers:
      * Prelude: layers 0..25 (26 visits; L0..2 dense, L3..25 MoE)
      * Loop cycle 0: layers 26..53 (28 visits, global DSA-MLA KV cache + cycle-0 damp gate)
      * Loop cycle 1: layers 26..53 (28 visits, joint softmax over cycle-0 indexed KV + cycle-1 SWA-128 KV + cycle-1 damp gate)
      * Coda: layers 54..77 (24 visits, resumes cycle-0 IndexShare chain)
  - Absorbed Multi-head Latent Attention (MLA) with interleaved RoPE (`rope_theta=8e6`)
  - DeepSeek Sparse Attention (DSA) Lightning Indexer with orthonormal Hadamard transform & IndexShare across layers/cycles
  - Compact INT4-g64 dense trunk (~9.2 GiB HBM) + FP32 routers/norms (~0.5 GiB) + CPU-streamed `token_embd.weight`
  - 3-tier TpuSyncExpertPool (TPU HBM <-> /dev/shm DMA slab <-> zero-slab on-demand SSD GGUF dequantizer) for 75*256 = 19,200 experts
  - Pure IEEE-FP32 activations & FP32 KV caches for strict <5% CPU-vs-TPU layer-by-layer numerical parity
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siphon.gguf_io import GgufModelReader, dequant_raw_to_int4_g64
from siphon.parity import record_layer
from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    eval_int4_g64_moe_chunk,
    qwen4_expert_layout,
)
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GlmLoopConfig:
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    num_hidden_layers: int = 78
    first_k_dense_replace: int = 3
    num_attention_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    indexer_norm_eps: float = 1e-6
    indexer_full: Tuple[bool, ...] = ()
    loop_start: int = 26
    loop_end: int = 54
    loop_cycles: int = 2
    loop_swa_window: int = 128
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    moe_intermediate_size: int = 2048
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 8000000.0
    eos_token_id: int = 154820

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def loop_width(self) -> int:
        return max(0, self.loop_end - self.loop_start)

    @property
    def has_loop(self) -> bool:
        return self.loop_cycles >= 2 and self.loop_width > 0

    @property
    def effective_num_hidden_layers(self) -> int:
        if not self.has_loop:
            return self.num_hidden_layers
        return self.num_hidden_layers + (self.loop_cycles - 1) * self.loop_width

    @classmethod
    def from_gguf(cls, reader: GgufModelReader) -> "GlmLoopConfig":
        arch = reader.arch or "glm-loop"
        m = reader.meta

        def ga(keys: Sequence[str], default=None):
            for k in keys:
                fk = f"{arch}.{k}"
                if fk in m:
                    return m[fk]
                if k in m:
                    return m[k]
            return default

        def gi(keys: Sequence[str], default: int) -> int:
            v = ga(keys, None)
            if v is None:
                return default
            if isinstance(v, (list, tuple, np.ndarray)):
                return int(v[0]) if len(v) > 0 else default
            return int(v)

        def gf(keys: Sequence[str], default: float) -> float:
            v = ga(keys, None)
            if v is None:
                return default
            if isinstance(v, (list, tuple, np.ndarray)):
                return float(v[0]) if len(v) > 0 else default
            return float(v)

        def gb(keys: Sequence[str], default: bool) -> bool:
            v = ga(keys, None)
            if v is None:
                return default
            return bool(v)

        n_layers = gi(["block_count"], 78)
        vocab = int(reader.tensors["token_embd.weight"].dims[1])
        qk_head_dim = gi(["attention.key_length_mla", "attention.key_length"], 256)
        v_head_dim = gi(["attention.value_length_mla", "attention.value_length"], 256)
        qk_rope_head_dim = gi(["rope.dimension_count"], 64)
        qk_nope_head_dim = qk_head_dim - qk_rope_head_dim

        # Indexer types: 1 = full, 0 = shared (default: L0,1,2 and i % 4 == 2)
        raw_ix = ga(["attention.indexer.types"], None)
        if raw_ix is not None:
            ix_full = tuple(bool(int(x)) for x in list(raw_ix)[:n_layers])
        else:
            ix_full = tuple((i < 3 or (i % 4 == 2)) for i in range(n_layers))

        # Loop config (only active when loop.count >= 2)
        is_loop_arch = arch in ("glm-loop", "glm_loop") or (ga(["loop.count"], None) is not None)
        if is_loop_arch:
            loop_start = gi(["loop.start", "loop_start"], 26)
            loop_end = gi(["loop.end", "loop_end"], 54)
            loop_cycles = gi(["loop.count", "loop_count"], 2)
            loop_swa = gi(["attention.sliding_window"], 128)
        else:
            loop_start = 0
            loop_end = 0
            loop_cycles = 1
            loop_swa = 0

        # expert_feed_forward_length may be scalar or per-layer array
        raw_moe_ff = ga(["expert_feed_forward_length"], 2048)
        if isinstance(raw_moe_ff, (list, tuple, np.ndarray)):
            nz = [int(x) for x in raw_moe_ff if int(x) > 0]
            moe_ff = nz[0] if nz else 2048
        else:
            moe_ff = int(raw_moe_ff)

        return cls(
            vocab_size=vocab,
            hidden_size=gi(["embedding_length"], 6144),
            intermediate_size=gi(["feed_forward_length"], 12288),
            num_hidden_layers=n_layers,
            first_k_dense_replace=gi(["leading_dense_block_count"], 3),
            num_attention_heads=gi(["attention.head_count"], 64),
            q_lora_rank=gi(["attention.q_lora_rank"], 2048),
            kv_lora_rank=gi(["attention.kv_lora_rank"], 512),
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            index_n_heads=gi(["attention.indexer.head_count"], 32),
            index_head_dim=gi(["attention.indexer.key_length"], 128),
            index_topk=gi(["attention.indexer.top_k"], 2048),
            indexer_norm_eps=gf(["attention.layer_norm_epsilon"], 1e-6),
            indexer_full=ix_full,
            loop_start=loop_start,
            loop_end=loop_end,
            loop_cycles=loop_cycles,
            loop_swa_window=loop_swa,
            n_routed_experts=gi(["expert_count"], 256),
            num_experts_per_tok=gi(["expert_used_count"], 8),
            n_shared_experts=gi(["expert_shared_count"], 1),
            moe_intermediate_size=moe_ff,
            routed_scaling_factor=gf(["expert_weights_scale"], 2.5),
            norm_topk_prob=gb(["expert_weights_norm"], True),
            rms_norm_eps=gf(["attention.layer_norm_rms_epsilon"], 1e-5),
            rope_theta=gf(["rope.freq_base"], 8000000.0),
            eos_token_id=int(m.get("tokenizer.ggml.eos_token_id", 154820)),
        )


# ---------------------------------------------------------------------------
# Compact INT4-g64 linear & batched-3D linear modules + math primitives
# ---------------------------------------------------------------------------

class Int4G64Lin(nn.Module):
    """Tile-dense INT4-g64 linear layer in TPU HBM (0.53125 B/param, zero (8,128) tile waste)."""

    def __init__(self, p_i32: torch.Tensor, s_bf16: torch.Tensor, rows: int, cols: int):
        super().__init__()
        self.rows = rows
        self.cols = cols
        # Pack narrow scale/weight tensors into [-1, 128] tiles when non-chunked to avoid TPU (8,128) padding bloat
        self._p_tiled = (rows <= 32768) and ((cols // 8) % 128 != 0) and (p_i32.numel() % 128 == 0)
        self._s_tiled = (rows <= 32768) and ((cols // 64) % 128 != 0) and (s_bf16.numel() % 128 == 0)
        self.register_buffer("p", p_i32.reshape(-1, 128) if self._p_tiled else p_i32, persistent=False)
        self.register_buffer("s", s_bf16.reshape(-1, 128) if self._s_tiled else s_bf16, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from siphon.kernels import int4_g64_linear_fast, is_fast_mode

        if is_fast_mode() and x.device.type == "tpu":
            return int4_g64_linear_fast(
                x, self.p, self.s, self.rows, self.cols, p_tiled=self._p_tiled, s_tiled=self._s_tiled
            )
        if self.rows <= 32768:
            p_2d = self.p.reshape(self.rows, self.cols // 8) if self._p_tiled else self.p
            s_2d = self.s.reshape(self.rows, self.cols // 64) if self._s_tiled else self.s
            p_u8 = p_2d.view(torch.uint8)
            lo = (p_u8 & 0x0F).to(torch.int8) - 8
            hi = ((p_u8 >> 4) & 0x0F).to(torch.int8) - 8
            w = (
                torch.stack([lo, hi], dim=-1)
                .reshape(self.rows, self.cols // 64, 64)
                .to(torch.bfloat16)
                * s_2d.unsqueeze(-1)
            ).reshape(self.rows, self.cols)
            return bf16_matmul_f32(x, w.transpose(-1, -2))
        parts = []
        for r0 in range(0, self.rows, 32768):
            r1 = min(self.rows, r0 + 32768)
            nr = r1 - r0
            p_u8 = self.p[r0:r1].view(torch.uint8)
            lo = (p_u8 & 0x0F).to(torch.int8) - 8
            hi = ((p_u8 >> 4) & 0x0F).to(torch.int8) - 8
            w = (
                torch.stack([lo, hi], dim=-1)
                .reshape(nr, self.cols // 64, 64)
                .to(torch.bfloat16)
                * self.s[r0:r1].unsqueeze(-1)
            ).reshape(nr, self.cols)
            parts.append(bf16_matmul_f32(x, w.transpose(-1, -2)))
        return torch.cat(parts, dim=-1)


class Int4G64Batched3D(nn.Module):
    """Tile-dense INT4-g64 3D weight `[H, out_h, in_h]` (MLA `wk_b`/`wv_b`, zero TPU tile waste)."""

    def __init__(self, p_i32: torch.Tensor, s_bf16: torch.Tensor, h: int, out_h: int, in_h: int):
        super().__init__()
        self.h = h
        self.out_h = out_h
        self.in_h = in_h
        self._p_tiled = (p_i32.numel() % 128 == 0)
        self._s_tiled = (s_bf16.numel() % 128 == 0)
        self.register_buffer("p", p_i32.reshape(-1, 128) if self._p_tiled else p_i32, persistent=False)
        self.register_buffer("s", s_bf16.reshape(-1, 128) if self._s_tiled else s_bf16, persistent=False)

    def unpack_f32(self) -> torch.Tensor:
        p_2d = self.p.reshape(self.h * self.out_h, self.in_h // 8) if self._p_tiled else self.p
        s_2d = self.s.reshape(self.h * self.out_h, self.in_h // 64) if self._s_tiled else self.s
        p_u8 = p_2d.view(torch.uint8)
        lo = (p_u8 & 0x0F).to(torch.int8) - 8
        hi = ((p_u8 >> 4) & 0x0F).to(torch.int8) - 8
        w = (
            torch.stack([lo, hi], dim=-1)
            .reshape(self.h * self.out_h, self.in_h // 64, 64)
            .to(torch.bfloat16)
            * s_2d.unsqueeze(-1)
        ).reshape(self.h, self.out_h, self.in_h)
        return w.to(torch.float32)


def _rms_norm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.to(torch.float32)
    return y


def _layer_norm_f32(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    mean = torch.mean(xf, dim=-1, keepdim=True)
    var = torch.mean((xf - mean) ** 2, dim=-1, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + eps) * w.to(torch.float32) + b.to(torch.float32)


def _orthonormal_hadamard_np(dim: int) -> np.ndarray:
    """Build exact `[dim, dim]` orthonormal Sylvester Walsh-Hadamard matrix (H / sqrt(dim))."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dim must be a power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(dim))).astype(np.float32)


def _rope_inv_freq_np(dim: int, theta: float) -> np.ndarray:
    half = dim // 2
    return np.array([1.0 / (theta ** (2.0 * i / dim)) for i in range(half)], dtype=np.float32)


def _apply_interleaved_rope(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """Apply standard interleaved RoPE over all channels of `x [T, ..., rd]`."""
    rot = x.to(torch.float32)
    ang = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, rd//2]
    while ang.ndim < rot.ndim:
        ang = ang.unsqueeze(1)
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    even = rot[..., 0::2]
    odd = rot[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    return torch.stack([out_even, out_odd], dim=-1).reshape_as(rot)


# ---------------------------------------------------------------------------
# Layer & Cache structures
# ---------------------------------------------------------------------------

class GlmLoopLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        is_dense: bool,
        is_indexer_full: bool,
        indexer_slot: int,
        mods: nn.ModuleDict,
        bufs: Dict[str, torch.Tensor],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_dense = is_dense
        self.is_indexer_full = is_indexer_full
        self.indexer_slot = indexer_slot
        self.mods = mods
        for k, v in bufs.items():
            self.register_buffer(k, v, persistent=False)


class GlmLoopCache:
    """Preallocated FP32 MLA KV cache (pass 1 + pass 2 loop window) and DSA indexer K cache."""

    def __init__(self, cfg: GlmLoopConfig, max_ctx: int, device: torch.device):
        self.cfg = cfg
        self.max_ctx = max_ctx
        self.device = device
        self.pos = 0
        kv_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
        self.slot_ids = torch.arange(max_ctx, dtype=torch.int32, device=device)
        # Pass-1 / main MLA compressed KV banks (one per physical layer 0..n_phys-1)
        self.kv_base: List[torch.Tensor] = [
            torch.zeros((max_ctx, kv_dim), dtype=torch.float32, device=device)
            for _ in range(cfg.num_hidden_layers)
        ]
        # Pass-2 sliding-window MLA compressed KV banks (one per looped layer)
        self.kv_loop2: List[torch.Tensor] = [
            torch.zeros((max_ctx, kv_dim), dtype=torch.float32, device=device)
            for _ in range(cfg.loop_width if cfg.has_loop else 0)
        ]
        # Full indexer K caches (one per full-indexer physical layer)
        n_full_idx = sum(1 for x in cfg.indexer_full if x)
        self.idx_k: List[torch.Tensor] = [
            torch.zeros((max_ctx, cfg.index_head_dim), dtype=torch.float32, device=device)
            for _ in range(n_full_idx)
        ]


# ---------------------------------------------------------------------------
# GLM-5.4 Model
# ---------------------------------------------------------------------------

class GlmLoopModel(nn.Module):
    def __init__(
        self,
        cfg: GlmLoopConfig,
        reader: Optional[GgufModelReader],
        final_norm: torch.Tensor,
        lm_head: nn.Module,
        layers: List[GlmLoopLayer],
        rope_inv_freq: torch.Tensor,
        hadamard_mat: torch.Tensor,
        loop_gate_w: Optional[List[torch.Tensor]],
        loop_gate_b: Optional[List[torch.Tensor]],
        expert_pool: Optional[TpuSyncExpertPool],
        expert_layout: Optional[dict],
        device: torch.device,
        embed_weight_cpu: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.reader = reader
        self.device = device
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.lm_head = lm_head
        self.layers = nn.ModuleList(layers)
        self.register_buffer("rope_inv_freq", rope_inv_freq, persistent=False)
        self.register_buffer("hadamard_mat", hadamard_mat, persistent=False)
        if loop_gate_w is not None and loop_gate_b is not None:
            for ci, (gw, gb) in enumerate(zip(loop_gate_w, loop_gate_b)):
                self.register_buffer(f"loop_gate_w_{ci}", gw, persistent=False)
                self.register_buffer(f"loop_gate_b_{ci}", gb, persistent=False)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        self._embed_weight_cpu = embed_weight_cpu

    def create_cache(self, max_ctx: int = 4096) -> GlmLoopCache:
        return GlmLoopCache(self.cfg, max_ctx, self.device)

    def _embed_tokens(self, token_ids: Sequence[int]) -> torch.Tensor:
        if self._embed_weight_cpu is not None:
            idx = torch.tensor(list(token_ids), dtype=torch.long)
            return self._embed_weight_cpu.index_select(0, idx).to(device=self.device, dtype=torch.float32)
        assert self.reader is not None
        rows = [self.reader.read_row_f32("token_embd.weight", int(tid)) for tid in token_ids]
        return torch.from_numpy(np.stack(rows, axis=0)).to(device=self.device, dtype=torch.float32)

    def _run_layer(
        self,
        lay: GlmLoopLayer,
        h: torch.Tensor,
        positions: torch.Tensor,
        pos_long: torch.Tensor,
        causal_mask: torch.Tensor,
        swa_mask: Optional[torch.Tensor],
        cache: GlmLoopCache,
        *,
        is_second_pass: bool,
        loop_offset: int,
        prev_topk_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        T = h.shape[0]
        il = lay.layer_idx
        kq_scale = 1.0 / math.sqrt(float(cfg.qk_head_dim))
        idx_q_scale = 1.0 / math.sqrt(float(cfg.index_head_dim))
        idx_w_scale = 1.0 / math.sqrt(float(cfg.index_n_heads))

        residual = h
        cur = _rms_norm(h, lay.attn_norm, cfg.rms_norm_eps)

        # 1. Query LoRA
        qr = _rms_norm(lay.mods["wq_a"](cur), lay.q_a_norm, cfg.rms_norm_eps)  # [T, q_lora]

        # 2. DSA Lightning Indexer (full on cycle-0/prelude/coda full layers; shared otherwise)
        # Note: when cache.max_ctx <= cfg.index_topk, top-k selects all causal positions identically.
        if (not is_second_pass) and lay.is_indexer_full:
            if cache.max_ctx > cfg.index_topk:
                iq = lay.mods["idx_q_b"](qr).reshape(T, cfg.index_n_heads, cfg.index_head_dim)
                iq_rot, iq_pass = torch.split(
                    iq, [cfg.qk_rope_head_dim, cfg.index_head_dim - cfg.qk_rope_head_dim], dim=-1
                )
                iq_rot = _apply_interleaved_rope(iq_rot, positions, self.rope_inv_freq)
                iq = bf16_matmul_f32(torch.cat([iq_rot, iq_pass], dim=-1), self.hadamard_mat)

                ik = _layer_norm_f32(
                    lay.mods["idx_k"](cur), lay.idx_k_norm_w, lay.idx_k_norm_b, cfg.indexer_norm_eps
                )
                ik_rot, ik_pass = torch.split(
                    ik, [cfg.qk_rope_head_dim, cfg.index_head_dim - cfg.qk_rope_head_dim], dim=-1
                )
                ik_rot = _apply_interleaved_rope(ik_rot, positions, self.rope_inv_freq)
                ik = bf16_matmul_f32(torch.cat([ik_rot, ik_pass], dim=-1), self.hadamard_mat)

                cache.idx_k[lay.indexer_slot].index_copy_(0, pos_long, ik.to(torch.float32))

                ik_all = cache.idx_k[lay.indexer_slot]  # [max_ctx, idx_hd]
                # scores [T, H_idx, max_ctx]
                idx_dots = F.relu(bf16_einsum_f32("thd,md->thm", iq, ik_all) * idx_q_scale)
                iw = bf16_matmul_f32(cur, lay.idx_proj_w.transpose(-1, -2)) * idx_w_scale  # [T, H_idx]
                idx_scores = (idx_dots * iw.unsqueeze(-1)).sum(dim=1)  # [T, max_ctx]
                idx_scores = torch.where(causal_mask, idx_scores, torch.full_like(idx_scores, -1e30))
                k_sel = min(cfg.index_topk, cache.max_ctx)
                _, top_idx = torch.topk(idx_scores, k=k_sel, dim=-1)
                topk_mask = torch.zeros_like(causal_mask)
                topk_mask.scatter_(1, top_idx, True)
                topk_mask = topk_mask & causal_mask
            else:
                topk_mask = causal_mask
        else:
            assert prev_topk_mask is not None, f"Shared indexer layer {il} missing prev_topk_mask"
            topk_mask = prev_topk_mask

        # 3. Absorbed MLA projections
        q = lay.mods["wq_b"](qr).reshape(T, cfg.num_attention_heads, cfg.qk_head_dim)
        q_nope, q_pe = torch.split(q, [cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)
        q_pe = _apply_interleaved_rope(q_pe, positions, self.rope_inv_freq)

        kv_cmpr_pe = lay.mods["wkv_a"](cur)  # [T, kv_lora + qk_rope]
        kv_cmpr, k_pe = torch.split(kv_cmpr_pe, [cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=-1)
        kv_cmpr = _rms_norm(kv_cmpr, lay.kv_a_norm, cfg.rms_norm_eps)
        k_pe = _apply_interleaved_rope(k_pe, positions, self.rope_inv_freq)
        k_cur = torch.cat([kv_cmpr, k_pe], dim=-1).to(torch.float32)  # [T, kv_lora + qk_rope]

        # Absorb wk_b [H, kv_lora, qk_nope] into q_nope [T, H, qk_nope] -> [T, H, kv_lora]
        from siphon.kernels import int4_g64_batched3d_einsum_fast, is_fast_mode

        if is_fast_mode() and self.device.type == "tpu":
            q_nope_abs = int4_g64_batched3d_einsum_fast("thn,hln->thl", q_nope, lay.mods["wk_b"])
        else:
            wk_b = lay.mods["wk_b"].unpack_f32()
            q_nope_abs = bf16_einsum_f32("thn,hln->thl", q_nope, wk_b)
            del wk_b
        q_full = torch.cat([q_nope_abs, q_pe], dim=-1)  # [T, H, kv_lora + qk_rope]

        # 4. Update KV cache & compute attention (Pass 2 attends jointly over Pass-1 base + Pass-2 SWA window)
        if is_second_pass:
            cache.kv_loop2[loop_offset].index_copy_(0, pos_long, k_cur)
            k_base = cache.kv_base[il]              # [max_ctx, kv_dim]
            k_win = cache.kv_loop2[loop_offset]     # [max_ctx, kv_dim]
            logits_base = bf16_einsum_f32("thc,mc->thm", q_full, k_base) * kq_scale
            logits_base = torch.where(topk_mask.unsqueeze(1), logits_base, torch.full_like(logits_base, -1e30))
            assert swa_mask is not None
            logits_win = bf16_einsum_f32("thc,mc->thm", q_full, k_win) * kq_scale
            logits_win = torch.where(swa_mask.unsqueeze(1), logits_win, torch.full_like(logits_win, -1e30))

            all_logits = torch.cat([logits_base, logits_win], dim=-1)  # [T, H, 2*max_ctx]
            probs = F.softmax(all_logits, dim=-1)
            p_base, p_win = torch.split(probs, [cache.max_ctx, cache.max_ctx], dim=-1)
            attn_latent = bf16_einsum_f32("thm,ml->thl", p_base, k_base[:, : cfg.kv_lora_rank]) + bf16_einsum_f32(
                "thm,ml->thl", p_win, k_win[:, : cfg.kv_lora_rank]
            )
        else:
            cache.kv_base[il].index_copy_(0, pos_long, k_cur)
            k_bank = cache.kv_base[il]
            attn_logits = bf16_einsum_f32("thc,mc->thm", q_full, k_bank) * kq_scale
            attn_logits = torch.where(topk_mask.unsqueeze(1), attn_logits, torch.full_like(attn_logits, -1e30))
            probs = F.softmax(attn_logits, dim=-1)
            attn_latent = bf16_einsum_f32("thm,ml->thl", probs, k_bank[:, : cfg.kv_lora_rank])

        # Expand values via wv_b [H, v_dim, kv_lora] -> [T, H, v_dim] -> wo
        if is_fast_mode() and self.device.type == "tpu":
            attn_heads = int4_g64_batched3d_einsum_fast("thl,hvl->thv", attn_latent, lay.mods["wv_b"])
        else:
            wv_b = lay.mods["wv_b"].unpack_f32()
            attn_heads = bf16_einsum_f32("thl,hvl->thv", attn_latent, wv_b)
            del wv_b
        attn_out = lay.mods["wo"](attn_heads.reshape(T, cfg.num_attention_heads * cfg.v_head_dim))

        ffn_inp = residual + attn_out
        x_ff = _rms_norm(ffn_inp, lay.ffn_norm, cfg.rms_norm_eps)

        # 5. FFN: Dense (L0..first_k_dense_replace-1) or Sigmoid-TopK MoE + Shared Expert
        if lay.is_dense:
            ffn_out = lay.mods["f_down"](F.silu(lay.mods["f_gate"](x_ff)) * lay.mods["f_up"](x_ff))
        else:
            # Shared expert
            sh_out = lay.mods["s_down"](F.silu(lay.mods["s_gate"](x_ff)) * lay.mods["s_up"](x_ff))

            # Sigmoid noaux_tc router in FP32
            r_logits = bf16_matmul_f32(x_ff, lay.gate_w.transpose(-1, -2))  # [T, E]
            scores = torch.sigmoid(r_logits)
            biased = scores + lay.gate_bias.unsqueeze(0)
            _, top_idx = torch.topk(biased, k=cfg.num_experts_per_tok, dim=-1)  # [T, K]
            top_w = torch.gather(scores, dim=-1, index=top_idx)
            if cfg.norm_topk_prob:
                top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
            top_w = top_w * cfg.routed_scaling_factor

            assert self.expert_pool is not None and self.expert_layout is not None
            moe_il = il - cfg.first_k_dense_replace
            top_idx_np = top_idx.cpu().numpy()
            routed_parts = []
            step_t = max(1, min(T, max(1, self.expert_pool.hbm_slots // cfg.num_experts_per_tok)))
            for t0 in range(0, T, step_t):
                t1 = min(T, t0 + step_t)
                all_gids = [
                    self.expert_pool.global_id(moe_il, int(e))
                    for row in top_idx_np[t0:t1]
                    for e in row
                ]
                slot_flat = self.expert_pool.ensure_resident_batch(all_gids)
                slot_mat = [
                    slot_flat[r * cfg.num_experts_per_tok : (r + 1) * cfg.num_experts_per_tok]
                    for r in range(t1 - t0)
                ]
                routed_parts.append(
                    eval_int4_g64_moe_chunk(
                        self.expert_pool.hbm_pool,
                        x_ff[t0:t1],
                        slot_mat,
                        top_w[t0:t1],
                        self.expert_layout,
                        chunk_k=1,
                        swiglu_limit=0.0,
                    )
                )
            routed_out = routed_parts[0] if len(routed_parts) == 1 else torch.cat(routed_parts, dim=0)
            ffn_out = sh_out + routed_out

        return ffn_inp + ffn_out, topk_mask

    @torch.no_grad()
    def forward(
        self,
        token_ids: Sequence[int],
        cache: GlmLoopCache,
        *,
        return_last_only: bool = True,
    ) -> torch.Tensor:
        cfg = self.cfg
        dev = self.device
        T = len(token_ids)
        start_pos = cache.pos
        positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
        pos_long = positions.to(torch.long)

        causal_mask = cache.slot_ids.unsqueeze(0) <= positions.unsqueeze(1)  # [T, max_ctx]
        swa_mask: Optional[torch.Tensor] = None
        if cfg.has_loop:
            swa_mask = causal_mask & (
                cache.slot_ids.unsqueeze(0) >= (positions - (cfg.loop_swa_window - 1)).unsqueeze(1)
            )

        h = self._embed_tokens(token_ids)  # [T, D] fp32
        record_layer("embed", h)

        f32_eps = float(torch.finfo(torch.float32).eps)
        visit = 0
        prev_topk: Optional[torch.Tensor] = None

        if not cfg.has_loop:
            for il in range(cfg.num_hidden_layers):
                h, prev_topk = self._run_layer(
                    self.layers[il],
                    h,
                    positions,
                    pos_long,
                    causal_mask,
                    None,
                    cache,
                    is_second_pass=False,
                    loop_offset=-1,
                    prev_topk_mask=prev_topk,
                )
                record_layer(f"layer.{il:02d}", h)
        else:
            # 1. Prelude (0 .. loop_start - 1)
            for il in range(cfg.loop_start):
                h, prev_topk = self._run_layer(
                    self.layers[il],
                    h,
                    positions,
                    pos_long,
                    causal_mask,
                    None,
                    cache,
                    is_second_pass=False,
                    loop_offset=-1,
                    prev_topk_mask=prev_topk,
                )
                record_layer(f"visit.{visit:03d}.layer.{il:02d}", h)
                visit += 1

            # 2. Loop cycles (cycle 0 = global indexed, cycle 1 = joint base + SWA-128)
            loop_topk: List[torch.Tensor] = []
            for cycle in range(cfg.loop_cycles):
                cycle_input = h
                gate_in = _rms_norm(cycle_input, None, f32_eps)
                gw = getattr(self, f"loop_gate_w_{cycle}")
                gb = getattr(self, f"loop_gate_b_{cycle}")
                beta = torch.sigmoid(bf16_matmul_f32(gate_in, gw.transpose(-1, -2)) + gb)  # [T, 1]

                for offset, il in enumerate(range(cfg.loop_start, cfg.loop_end)):
                    is_sec = cycle > 0
                    in_topk = prev_topk if not is_sec else loop_topk[offset]
                    h, cur_topk = self._run_layer(
                        self.layers[il],
                        h,
                        positions,
                        pos_long,
                        causal_mask,
                        swa_mask,
                        cache,
                        is_second_pass=is_sec,
                        loop_offset=offset,
                        prev_topk_mask=in_topk,
                    )
                    if not is_sec:
                        prev_topk = cur_topk
                        loop_topk.append(cur_topk)
                    record_layer(f"visit.{visit:03d}.layer.{il:02d}", h)
                    visit += 1

                h = cycle_input + beta * (h - cycle_input)
                record_layer(f"loop.cycle{cycle}_gate", h)

            # 3. Coda (loop_end .. num_hidden_layers - 1), resuming cycle 0's IndexShare chain
            for il in range(cfg.loop_end, cfg.num_hidden_layers):
                h, prev_topk = self._run_layer(
                    self.layers[il],
                    h,
                    positions,
                    pos_long,
                    causal_mask,
                    None,
                    cache,
                    is_second_pass=False,
                    loop_offset=-1,
                    prev_topk_mask=prev_topk,
                )
                record_layer(f"visit.{visit:03d}.layer.{il:02d}", h)
                visit += 1

        last_h = h[-1:] if return_last_only else h
        last_x = _rms_norm(last_h, self.final_norm, cfg.rms_norm_eps)
        logits = self.lm_head(last_x)
        cache.pos = start_pos + T
        return logits

    @classmethod
    def from_gguf(
        cls,
        model_path: str | Path,
        *,
        hbm_expert_gb: float = 3.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "GlmLoopModel":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        p_path = Path(model_path)
        reader = GgufModelReader(p_path, load_tokenizer_meta=False)
        cfg = GlmLoopConfig.from_gguf(reader)

        # Keep TPU expert HBM pool capped cleanly (~3.5 GiB) so the ~9.7 GiB 78-layer dense trunk fits 16 GiB v5e-1
        eff_hbm_gb = min(hbm_expert_gb, 4.0) if dev.type == "tpu" else min(hbm_expert_gb, 3.5)
        layout = qwen4_expert_layout(cfg.hidden_size, cfg.moe_intermediate_size)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        n_moe_layers = cfg.num_hidden_layers - cfg.first_k_dense_replace
        total_experts = n_moe_layers * cfg.n_routed_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((eff_hbm_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading GLM-5.4 from {p_path} on {dev} "
            f"(L={cfg.num_hidden_layers}->{cfg.effective_num_hidden_layers} eff, "
            f"loop={cfg.loop_start}..{cfg.loop_end}x{cfg.loop_cycles}, "
            f"E={cfg.n_routed_experts}xtop-{cfg.num_experts_per_tok}, "
            f"INT4-g64 slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)}/{total_experts})",
            flush=True,
        )

        def _make_i4(p_np: np.ndarray, s_np: np.ndarray) -> Int4G64Lin:
            rows = int(p_np.shape[0])
            cols = int(p_np.shape[1] * 2)
            p_i32 = np.ascontiguousarray(p_np).view(np.int32).reshape(rows, cols // 8)
            s_i16 = np.ascontiguousarray(s_np).view(np.int16).reshape(rows, cols // 64)
            return Int4G64Lin(
                torch.from_numpy(p_i32).to(device=dev),
                torch.from_numpy(s_i16).view(torch.bfloat16).to(device=dev),
                rows,
                cols,
            )

        def _make_i4_3d(name: str) -> Int4G64Batched3D:
            ent = reader.tensors[name]
            assert len(ent.dims) == 3, f"Expected 3D tensor for {name}, got {ent.dims}"
            in_h, out_h, h_cnt = int(ent.dims[0]), int(ent.dims[1]), int(ent.dims[2])
            raw = reader.get_raw_bytes(name)
            p_np, s_np = dequant_raw_to_int4_g64(raw, ent.qtype, h_cnt * out_h, in_h)
            p_i32 = np.ascontiguousarray(p_np).view(np.int32).reshape(h_cnt * out_h, in_h // 8)
            s_i16 = np.ascontiguousarray(s_np).view(np.int16).reshape(h_cnt * out_h, in_h // 64)
            return Int4G64Batched3D(
                torch.from_numpy(p_i32).to(device=dev),
                torch.from_numpy(s_i16).view(torch.bfloat16).to(device=dev),
                h_cnt,
                out_h,
                in_h,
            )

        def load_i4(name: str) -> Int4G64Lin:
            p_np, s_np = reader.get_int4_g64(name)
            return _make_i4(p_np, s_np)

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        final_norm = load_f32("output_norm.weight").reshape(-1)
        out_name = "output.weight" if reader.has_tensor("output.weight") else "token_embd.weight"
        lm_head = load_i4(out_name)

        loop_gate_w: Optional[List[torch.Tensor]] = None
        loop_gate_b: Optional[List[torch.Tensor]] = None
        if cfg.has_loop:
            loop_gate_w = []
            loop_gate_b = []
            for ci in range(cfg.loop_cycles):
                loop_gate_w.append(load_f32(f"loop_gate_{ci}.weight").reshape(1, cfg.hidden_size))
                loop_gate_b.append(load_f32(f"loop_gate_{ci}.bias").reshape(1))

        rope_inv_freq = torch.from_numpy(_rope_inv_freq_np(cfg.qk_rope_head_dim, cfg.rope_theta)).to(
            device=dev, dtype=torch.float32
        )
        hadamard_mat = torch.from_numpy(_orthonormal_hadamard_np(cfg.index_head_dim)).to(
            device=dev, dtype=torch.float32
        )

        layers: List[GlmLoopLayer] = []
        next_idx_slot = 0
        for il in range(cfg.num_hidden_layers):
            b = f"blk.{il}."
            is_dense = il < cfg.first_k_dense_replace
            is_ix_full = bool(cfg.indexer_full[il]) if il < len(cfg.indexer_full) else False
            ix_slot = next_idx_slot if is_ix_full else -1
            if is_ix_full:
                next_idx_slot += 1

            mods = nn.ModuleDict()
            bufs: Dict[str, torch.Tensor] = {}

            bufs["attn_norm"] = load_f32(f"{b}attn_norm.weight").reshape(-1)
            bufs["q_a_norm"] = load_f32(f"{b}attn_q_a_norm.weight").reshape(-1)
            bufs["kv_a_norm"] = load_f32(f"{b}attn_kv_a_norm.weight").reshape(-1)
            bufs["ffn_norm"] = load_f32(f"{b}ffn_norm.weight").reshape(-1)

            mods["wq_a"] = load_i4(f"{b}attn_q_a.weight")
            mods["wq_b"] = load_i4(f"{b}attn_q_b.weight")
            mods["wkv_a"] = load_i4(f"{b}attn_kv_a_mqa.weight")
            mods["wk_b"] = _make_i4_3d(f"{b}attn_k_b.weight")
            mods["wv_b"] = _make_i4_3d(f"{b}attn_v_b.weight")
            mods["wo"] = load_i4(f"{b}attn_output.weight")

            if is_ix_full:
                mods["idx_q_b"] = load_i4(f"{b}indexer.attn_q_b.weight")
                mods["idx_k"] = load_i4(f"{b}indexer.attn_k.weight")
                bufs["idx_k_norm_w"] = load_f32(f"{b}indexer.k_norm.weight").reshape(-1)
                bufs["idx_k_norm_b"] = load_f32(f"{b}indexer.k_norm.bias").reshape(-1)
                bufs["idx_proj_w"] = load_f32(f"{b}indexer.proj.weight").reshape(cfg.index_n_heads, cfg.hidden_size)

            if is_dense:
                mods["f_gate"] = load_i4(f"{b}ffn_gate.weight")
                mods["f_up"] = load_i4(f"{b}ffn_up.weight")
                mods["f_down"] = load_i4(f"{b}ffn_down.weight")
            else:
                bufs["gate_w"] = load_f32(f"{b}ffn_gate_inp.weight").reshape(cfg.n_routed_experts, cfg.hidden_size)
                if reader.has_tensor(f"{b}exp_probs_b.bias"):
                    bufs["gate_bias"] = load_f32(f"{b}exp_probs_b.bias").reshape(cfg.n_routed_experts)
                else:
                    bufs["gate_bias"] = torch.zeros(cfg.n_routed_experts, dtype=torch.float32, device=dev)
                mods["s_gate"] = load_i4(f"{b}ffn_gate_shexp.weight")
                mods["s_up"] = load_i4(f"{b}ffn_up_shexp.weight")
                mods["s_down"] = load_i4(f"{b}ffn_down_shexp.weight")

            layers.append(GlmLoopLayer(il, is_dense, is_ix_full, ix_slot, mods, bufs))
            if (il + 1) % 13 == 0 or il == cfg.num_hidden_layers - 1:
                print(
                    f"[siphon/torch]   loaded GLM-5.4 INT4-g64 dense trunk layer {il+1}/{cfg.num_hidden_layers}",
                    flush=True,
                )

        # On-demand Tier-3 SSD GGUF expert loader (0 GiB extra slab disk)
        def _load_glm54_expert(gid: int) -> np.ndarray:
            moe_il = gid // cfg.n_routed_experts
            il = moe_il + cfg.first_k_dense_replace
            e = gid % cfg.n_routed_experts
            b = f"blk.{il}."
            return reader.pack_single_expert_int4_g64(
                f"{b}ffn_gate_exps.weight",
                f"{b}ffn_up_exps.weight",
                f"{b}ffn_down_exps.weight",
                e,
                layout,
            )

        max_host_gb = 21.0 if dev.type == "tpu" else 8.0
        pool = TpuSyncExpertPool(
            num_layers=n_moe_layers,
            num_experts_per_layer=cfg.n_routed_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            max_host_gb=max_host_gb,
            model_uid=f"glm54_{p_path.stem[:20]}",
            on_demand_loader=_load_glm54_expert,
            ssd_loader_workers=8,
            device=dev,
        )
        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 32))))
        sync_device(dev)
        print(
            f"[siphon/torch] GLM-5.4 ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            reader=reader,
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
        )
