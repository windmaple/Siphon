"""DeepSeek-V4.1-Flash-1214 (40 layers, 4-stream Sinkhorn mHC, SWA+Compressed MLA, SSD Engram, 384x top-6 MoE) on TorchTPU + tpu-sync.

DeepSeek-V4.1-Flash-1214 architecture (GGUF + Engram IQ4_NL/Q8_0/BF16):
  - Compact INT4-g64 dense trunk (~4.2 GiB HBM) so all 40 dense layers + 6.5 GiB expert pool fit v5e-1 16 GiB HBM
  - CPU row-streamed `token_embd.weight` + SSD-streamed Engram n-gram lookup at layers 1 & 14 (with LRU row cache)
  - 4-stream Sinkhorn-Knopp mHC with DeepSeek-V4.1 shifted-pre wiring
  - Shared-KV SWA-128 + compressed KV (ratio R) + ReLU-weighted indexer + learned attention sinks + inverse RoPE + 8-group O-LoRA
  - sqrt-softplus biased top-6/384 MoE + clamped SwiGLU (lim=10.0) + 3-tier TpuSyncExpertPool with zero-slab on-demand IQ1_S/GGUF loader
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siphon.gguf_io import GgufModelReader, dequant_raw_to_f32, ggml_row_bytes
from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    eval_int4_g64_moe_chunk,
    qwen4_expert_layout,
)
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeepSeekV41Config:
    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    n_routed_experts: int = 384
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2304
    sliding_window: int = 128
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rms_norm_eps: float = 1e-6
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    rope_theta: float = 10000.0
    compress_rope_theta: float = 10000.0
    rope_orig_ctx: int = 4096
    rope_factor: float = 256.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    eos_token_id: int = 1
    compress_ratios: Tuple[int, ...] = ()
    kv_source_layers: Tuple[int, ...] = ()
    index_source_layers: Tuple[int, ...] = ()
    engram_layers: Tuple[int, ...] = ()

    @classmethod
    def from_gguf(cls, reader: GgufModelReader) -> "DeepSeekV41Config":
        arch = reader.arch or "deepseek41"
        m = reader.meta

        def ga(keys: Sequence[str], default):
            for k in keys:
                fk = f"{arch}.{k}"
                if fk in m:
                    return m[fk]
                if k in m:
                    return m[k]
            return default

        def gi(keys: Sequence[str], default: int) -> int:
            v = ga(keys, default)
            return int(v) if v is not None else default

        def gf(keys: Sequence[str], default: float) -> float:
            v = ga(keys, default)
            if isinstance(v, (list, tuple, np.ndarray)):
                return float(v[0]) if len(v) > 0 else default
            return float(v) if v is not None else default

        def giv(keys: Sequence[str], default: Sequence[int] = ()) -> Tuple[int, ...]:
            v = ga(keys, None)
            if v is None:
                return tuple(default)
            return tuple(int(x) for x in v)

        n_layers = gi(["block_count"], 40)
        vocab = int(reader.tensors["token_embd.weight"].dims[1])
        ratios = giv(["attention.compress_ratios"], [0] * n_layers)
        if len(ratios) < n_layers:
            ratios = ratios + (0,) * (n_layers - len(ratios))
        kv_src = giv(["attention.kv_source_layers", "kv_source_layer_ids"], ())
        ix_src = giv(["attention.indexer.source_layers", "index_source_layer_ids"], ())
        eg_layers = giv(["engram.layers", "engram.layer_ids", "engram_layer_ids", "ple.layers"], ())

        return cls(
            vocab_size=vocab,
            hidden_size=gi(["embedding_length"], 5120),
            num_hidden_layers=n_layers,
            num_attention_heads=gi(["attention.head_count"], 64),
            head_dim=gi(["attention.key_length"], 512),
            qk_rope_head_dim=gi(["rope.dimension_count"], 64),
            q_lora_rank=gi(["attention.q_lora_rank"], 1280),
            o_lora_rank=gi(["attention.output_lora_rank"], 1024),
            o_groups=gi(["attention.output_group_count"], 8),
            n_routed_experts=gi(["expert_count"], 384),
            num_experts_per_tok=gi(["expert_used_count"], 6),
            moe_intermediate_size=gi(["expert_feed_forward_length"], 2304),
            sliding_window=gi(["attention.sliding_window"], 128),
            hc_mult=gi(["hyper_connection.count"], 4),
            hc_sinkhorn_iters=gi(["hyper_connection.sinkhorn_iterations"], 20),
            hc_eps=gf(["hyper_connection.epsilon"], 1e-6),
            rms_norm_eps=gf(["attention.layer_norm_rms_epsilon"], 1e-6),
            routed_scaling_factor=gf(["expert_weights_scale"], 1.5),
            swiglu_limit=gf(["swiglu_clamp_exp"], 10.0),
            index_n_heads=gi(["attention.indexer.head_count"], 32),
            index_head_dim=gi(["attention.indexer.key_length"], 128),
            index_topk=gi(["attention.indexer.top_k"], 512),
            rope_theta=gf(["rope.freq_base"], 10000.0),
            compress_rope_theta=gf(["attention.compress_rope_freq_base"], 10000.0),
            rope_orig_ctx=gi(["rope.scaling.original_context_length"], 4096),
            rope_factor=gf(["rope.scaling.factor"], 256.0),
            rope_beta_fast=gf(["rope.scaling.yarn_beta_fast"], 32.0),
            rope_beta_slow=gf(["rope.scaling.yarn_beta_slow"], 1.0),
            eos_token_id=int(m.get("tokenizer.ggml.eos_token_id", 1)),
            compress_ratios=ratios[:n_layers],
            kv_source_layers=kv_src,
            index_source_layers=ix_src,
            engram_layers=eg_layers,
        )


# ---------------------------------------------------------------------------
# SSD Engram table reader (IQ4_NL / Q8_0 / Q6_K / BF16 GGUF)
# ---------------------------------------------------------------------------

class DS4EngramTable:
    """SSD-streamed n-gram Engram table for DeepSeek-V4.1-Flash-1214 (layers 1 & 14)."""

    def __init__(
        self,
        main_reader: GgufModelReader,
        engram_reader: Optional[GgufModelReader],
        cfg: DeepSeekV41Config,
        cache_cap: int = 32768,
    ):
        self.enabled = False
        self.cfg = cfg
        self.engram_reader = engram_reader
        self._cache: OrderedDict[Tuple[int, int], np.ndarray] = OrderedDict()
        self._cache_cap = cache_cap
        self.ssd_reads = 0
        self.cache_hits = 0

        if not cfg.engram_layers or engram_reader is None:
            return

        arch = main_reader.arch or "deepseek41"
        meta = dict(main_reader.meta)
        meta.update(engram_reader.meta)

        def ga(keys: Sequence[str], default=None):
            for k in keys:
                if f"{arch}.{k}" in meta:
                    return meta[f"{arch}.{k}"]
                if k in meta:
                    return meta[k]
            return default

        # Support both direct engram.* metadata and ple.* metadata or int tensors
        def load_int_tensor_or_meta(tname: str, mkeys: Sequence[str], is_i32: bool = False):
            v = ga(mkeys)
            if v is not None:
                return np.asarray(v, dtype=np.int64)
            for r in (main_reader, engram_reader):
                if r.has_tensor(tname):
                    raw = r.get_raw_bytes(tname)
                    dt = np.int32 if is_i32 else np.int64
                    return np.frombuffer(raw.tobytes(), dtype=dt).astype(np.int64)
            return None

        self.ngram = int(ga(["engram.max_ngram_size", "engram_max_ngram_size", "ple.ngram_size"], 4))
        self.heads = int(ga(["engram.head_count", "engram_n_heads", "ple.heads_per_ngram"], 8))
        self.hd = int(ga(["engram.head_dim", "engram_head_dim", "engram.key_length", "embedding_length_per_layer_input"], 256))
        pad_tok = int(ga(["engram.pad_token_id", "engram_pad_token_id", "engram.pad_id"], 2))
        self.cols = (self.ngram - 1) * self.heads
        nl = len(cfg.engram_layers)

        tok_map = load_int_tensor_or_meta("engram_token_map.weight", ["engram.token_map"], is_i32=True)
        mult = load_int_tensor_or_meta("engram_multipliers.weight", ["engram.multipliers", "ple.layer_multipliers"])
        primes = load_int_tensor_or_meta("engram_primes.weight", ["engram.primes", "ple.head_vocab_sizes"])
        offs = load_int_tensor_or_meta("engram_offsets.weight", ["engram.offsets", "ple.head_offsets"])

        if tok_map is None or mult is None or primes is None or offs is None:
            print("[siphon/torch] Warning: DeepSeek-V4.1 Engram metadata incomplete; running without Engram", flush=True)
            return

        # Convert ple.head_offsets (global) to per-layer offsets if needed
        if ga(["engram.offsets"]) is None and ga(["ple.head_offsets"]) is not None:
            per_offs = np.empty_like(offs)
            layer_rows = []
            for li in range(nl):
                base = int(offs[li * self.cols])
                for c in range(self.cols):
                    per_offs[li * self.cols + c] = offs[li * self.cols + c] - base
                layer_rows.append(int(offs[(li + 1) * self.cols - 1] + primes[(li + 1) * self.cols - 1] - base))
            offs = per_offs
        else:
            layer_rows = [int(np.sum(primes[li * self.cols : (li + 1) * self.cols])) for li in range(nl)]

        self.eg_map = np.zeros(cfg.vocab_size, dtype=np.int64)
        copy_n = min(len(self.eg_map), len(tok_map))
        self.eg_map[:copy_n] = tok_map[:copy_n]
        self.eg_pad = int(self.eg_map[pad_tok]) if 0 <= pad_tok < len(self.eg_map) else 0
        self.eg_mult = mult.reshape(nl, self.ngram)
        self.eg_primes = primes.reshape(nl, self.cols)
        self.eg_off = offs.reshape(nl, self.cols)

        # Resolve per-layer (fd, abs_offset, qtype, row_bytes)
        self.layer_tables: List[Tuple[int, int, int, int]] = []
        if engram_reader.has_tensor("per_layer_token_embd.weight"):
            ent = engram_reader.tensors["per_layer_token_embd.weight"]
            rb = ggml_row_bytes(ent.qtype, int(ent.dims[0]))
            self.hd = int(ent.dims[0])
            start_row = 0
            for li in range(nl):
                self.layer_tables.append((ent.fd, ent.abs_offset + start_row * rb, ent.qtype, rb))
                start_row += layer_rows[li]
        else:
            for il in cfg.engram_layers:
                ent = None
                for suf in ("engram_embd.weight", "engram_embed.weight", "ple.weight"):
                    nm = f"blk.{il}.{suf}"
                    if engram_reader.has_tensor(nm):
                        ent = engram_reader.tensors[nm]
                        break
                    if main_reader.has_tensor(nm):
                        ent = main_reader.tensors[nm]
                        break
                if ent is None:
                    print(f"[siphon/torch] Warning: missing Engram tensor for layer {il}; disabling Engram", flush=True)
                    return
                rb = ggml_row_bytes(ent.qtype, int(ent.dims[0]))
                self.hd = int(ent.dims[0])
                self.layer_tables.append((ent.fd, ent.abs_offset, ent.qtype, rb))

        self.enabled = True

    def lookup(self, li: int, all_tokens: Sequence[int], start_pos: int, n_tok: int) -> np.ndarray:
        """Return float32 [n_tok, cols * hd] Engram embeddings for positions start_pos..start_pos+n_tok-1."""
        out = np.zeros((n_tok, self.cols, self.hd), dtype=np.float32)
        if not self.enabled:
            return out.reshape(n_tok, self.cols * self.hd)

        fd, base_off, qtype, rb = self.layer_tables[li]
        mult_l = self.eg_mult[li]
        primes_l = self.eg_primes[li]
        off_l = self.eg_off[li]
        vlen = len(self.eg_map)

        for t in range(n_tok):
            p = start_pos + t
            prod = np.empty(self.ngram, dtype=np.int64)
            for s in range(self.ngram):
                if p < s:
                    tk = self.eg_pad
                else:
                    tid = int(all_tokens[p - s])
                    tk = int(self.eg_map[tid]) if 0 <= tid < vlen else self.eg_pad
                prod[s] = np.int64(tk) * np.int64(mult_l[s])
            rolling = np.int64(prod[0])
            for n in range(1, self.ngram):
                rolling = np.bitwise_xor(rolling, prod[n])
                r_int = int(rolling)
                for hh in range(self.heads):
                    c = (n - 1) * self.heads + hh
                    # Match C++ int64 remainder (rolling % prime + off)
                    pr = int(primes_l[c])
                    rem = r_int % pr if r_int >= 0 else -((-r_int) % pr)
                    rid = rem + int(off_l[c])
                    key = (li, rid)
                    hit = self._cache.get(key)
                    if hit is not None:
                        self._cache.move_to_end(key)
                        out[t, c] = hit
                        self.cache_hits += 1
                    else:
                        raw = os.pread(fd, rb, base_off + rid * rb)
                        vec = dequant_raw_to_f32(np.frombuffer(raw, dtype=np.uint8), qtype, 1, self.hd)[0]
                        out[t, c] = vec
                        self.ssd_reads += 1
                        if len(self._cache) >= self._cache_cap:
                            self._cache.popitem(last=False)
                        self._cache[key] = vec

        return out.reshape(n_tok, self.cols * self.hd)

    def close(self) -> None:
        if self.engram_reader is not None:
            self.engram_reader.close()


# ---------------------------------------------------------------------------
# Compact INT4-g64 dense linear + math helpers
# ---------------------------------------------------------------------------

class Int4G64Lin(nn.Module):
    """Compact INT4-g64 linear layer stored as TPU-tile-dense 2D int32 + 2D bf16 (0.5625 B/param)."""

    def __init__(self, packed_i32: torch.Tensor, scales_bf16: torch.Tensor, rows: int, cols: int):
        super().__init__()
        self.register_buffer("p", packed_i32, persistent=False)   # [rows, cols // 8] int32
        self.register_buffer("s", scales_bf16, persistent=False)  # [rows, cols // 64] bf16
        self.rows = rows
        self.cols = cols

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from siphon.kernels import int4_g64_linear_fast, is_fast_mode

        if is_fast_mode() and x.device.type == "tpu":
            return int4_g64_linear_fast(x, self.p, self.s, self.rows, self.cols)
        if self.rows <= 32768:
            p_u8 = self.p.view(torch.uint8)  # [rows, cols // 2]
            lo = (p_u8 & 0x0F).to(torch.int8) - 8
            hi = ((p_u8 >> 4) & 0x0F).to(torch.int8) - 8
            w = (
                torch.stack([lo, hi], dim=-1)
                .reshape(self.rows, self.cols // 64, 64)
                .to(torch.bfloat16)
                * self.s.unsqueeze(-1)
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


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf * inv * w.to(torch.float32)


def _rope_freqs_np(dim: int, original: int, base: float, factor: float, beta_fast: float, beta_slow: float) -> np.ndarray:
    half = dim // 2
    f = np.array([1.0 / (base ** (2.0 * i / dim)) for i in range(half)], dtype=np.float32)
    if original > 0:
        def corr(rot: float) -> float:
            return dim * math.log(original / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(math.floor(corr(beta_fast)), 0.0)
        high = min(math.ceil(corr(beta_slow)), float(dim - 1))
        den = max(high - low, 1e-3)
        for i in range(half):
            ramp = min(1.0, max(0.0, (float(i) - low) / den))
            smooth = 1.0 - ramp
            f[i] = np.float32(f[i] / factor * (1.0 - smooth) + f[i] * smooth)
    return f


def _apply_tail_interleaved_rope(
    x: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor, rd: int, inverse: bool = False
) -> torch.Tensor:
    """Apply interleaved RoPE (or inverse RoPE) to the LAST `rd` channels of `x [..., D]`."""
    head_part = x[..., :-rd]
    rot = x[..., -rd:].to(torch.float32)
    ang = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)  # [T, rd//2]
    while ang.ndim < rot.ndim:
        ang = ang.unsqueeze(1)
    cos = torch.cos(ang)
    sin = -torch.sin(ang) if inverse else torch.sin(ang)
    even = rot[..., 0::2]
    odd = rot[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    rot_out = torch.stack([out_even, out_odd], dim=-1).reshape_as(rot)
    return torch.cat([head_part.to(torch.float32), rot_out], dim=-1)


def _hc_mix_split(
    h: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc: int,
    iters: int,
    eps: float,
    hc_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1 4-stream Sinkhorn-Knopp mHC split (matches hc_mix_kernel + hc_split_body)."""
    from siphon.kernels import hc_mix_split_fast, is_fast_mode

    if is_fast_mode() and h.device.type == "tpu":
        return hc_mix_split_fast(h, fn, scale, base, hc, iters, eps, hc_eps)
    T = h.shape[0]
    h_flat = h.reshape(T, -1).to(torch.float32)
    inv_rms = torch.rsqrt(torch.mean(h_flat * h_flat, dim=-1, keepdim=True) + eps)
    mx = bf16_matmul_f32(h_flat, fn.transpose(-1, -2)) * inv_rms  # [T, (2+hc)*hc]

    pre = torch.sigmoid(mx[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = 2.0 * torch.sigmoid(mx[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    c = (mx[:, 2 * hc : 2 * hc + hc * hc] * scale[2] + base[2 * hc : 2 * hc + hc * hc]).reshape(T, hc, hc)

    c = F.softmax(c, dim=-1) + hc_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(1, iters):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, c


def _hc_pre_norm(h: torch.Tensor, pre: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    a = (pre.unsqueeze(-1) * h).sum(dim=1)
    return _rms_norm(a, norm_w, eps)


def _hc_post(y: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    # Matches hc_post_kernel: out[t, k, e] = post[t, k] * y[t, e] + sum_j comb[t, j, k] * h[t, j, e]
    return post.unsqueeze(-1) * y.unsqueeze(1) + (comb.unsqueeze(-1) * h.unsqueeze(2)).sum(dim=1)


def _swiglu_clamped(g: torch.Tensor, u: torch.Tensor, lim: float) -> torch.Tensor:
    if lim > 0.0:
        g = torch.clamp(g, max=lim)
        u = torch.clamp(u, min=-lim, max=lim)
    return F.silu(g) * u


# ---------------------------------------------------------------------------
# Layer & Cache structures
# ---------------------------------------------------------------------------

class DS4Layer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        ratio: int,
        kv_src: bool,
        ix_src: bool,
        src_idx: int,
        eg_idx: int,
        mods: nn.ModuleDict,
        bufs: Dict[str, torch.Tensor],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ratio = ratio
        self.kv_src = kv_src
        self.ix_src = ix_src
        self.src_idx = src_idx
        self.eg_idx = eg_idx
        self.mods = mods
        for k, v in bufs.items():
            self.register_buffer(k, v, persistent=False)


class DS4Cache:
    """Static-shape KV window + compressed KV + indexer key caches for DeepSeek-V4.1."""

    def __init__(self, cfg: DeepSeekV41Config, max_ctx: int, src_ratios: List[int], device: torch.device):
        self.max_ctx = max_ctx
        self.pos = 0
        self.tokens: List[int] = []
        self.slot_ids = torch.arange(max_ctx, dtype=torch.int32, device=device)

        # Per-layer window KV cache [max_ctx, HD] bf16 (fixed static shape -> zero XLA recompilation!)
        self.win_kv: List[torch.Tensor] = [
            torch.zeros((max_ctx, cfg.head_dim), dtype=torch.float32, device=device)
            for _ in range(cfg.num_hidden_layers)
        ]

        # Shared compressed KV & index key sources
        self.src_ratios = src_ratios
        self.src_ckv: List[torch.Tensor] = []
        self.src_ik: List[torch.Tensor] = []
        self.src_c_kv_buf: List[Optional[torch.Tensor]] = []
        self.src_c_sc_buf: List[Optional[torch.Tensor]] = []
        self.src_slot_ids: List[torch.Tensor] = []
        for r in src_ratios:
            cap = max(1, (max_ctx + r - 1) // r + 1)
            self.src_ckv.append(torch.zeros((cap, cfg.head_dim), dtype=torch.float32, device=device))
            self.src_ik.append(torch.zeros((cap, cfg.index_head_dim), dtype=torch.float32, device=device))
            self.src_slot_ids.append(torch.arange(cap, dtype=torch.int32, device=device))
            if r > 1:
                self.src_c_kv_buf.append(torch.zeros((r, cfg.head_dim), dtype=torch.float32, device=device))
                self.src_c_sc_buf.append(torch.zeros((r, cfg.head_dim), dtype=torch.float32, device=device))
            else:
                self.src_c_kv_buf.append(None)
                self.src_c_sc_buf.append(None)

        # Latest indexer selection mask per layer chain (updated by ix_src layers, reused by following layers)
        self.last_sel_mask: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# Full DeepSeek-V4.1-Flash-1214 Model
# ---------------------------------------------------------------------------

class DeepSeekV41Model:
    """DeepSeek-V4.1-Flash-1214 inference model on TorchTPU + 3-tier `tpu-sync-torch`."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        reader: GgufModelReader,
        final_norm: torch.Tensor,
        lm_head: Int4G64Lin,
        layers: List[DS4Layer],
        src_ratios: List[int],
        freqs_win: torch.Tensor,
        freqs_comp: torch.Tensor,
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        engram_table: DS4EngramTable,
        device: torch.device,
    ):
        self.cfg = cfg
        self.reader = reader
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.layers = layers
        self.src_ratios = src_ratios
        self.freqs_win = freqs_win
        self.freqs_comp = freqs_comp
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        self.engram_table = engram_table
        self.device = device
        self._emb_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def create_cache(self, max_ctx: int = 4096) -> DS4Cache:
        return DS4Cache(self.cfg, max_ctx, self.src_ratios, self.device)

    def reset_telemetry(self) -> None:
        self.expert_pool.reset_telemetry()
        self.engram_table.ssd_reads = 0
        self.engram_table.cache_hits = 0

    @property
    def backend_name(self) -> str:
        return self.expert_pool.backend_name

    def close(self) -> None:
        self.expert_pool.close()
        self.engram_table.close()
        self.reader.close()

    def _embed_tokens(self, token_ids: Sequence[int]) -> torch.Tensor:
        rows = []
        for tid in token_ids:
            it = int(tid)
            vec = self._emb_cache.get(it)
            if vec is None:
                vec = self.reader.read_row_f32("token_embd.weight", it)
                if len(self._emb_cache) >= 8192:
                    self._emb_cache.popitem(last=False)
                self._emb_cache[it] = vec
            else:
                self._emb_cache.move_to_end(it)
            rows.append(vec)
        arr = np.stack(rows, axis=0).astype(np.float32)
        return torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def forward(
        self, token_ids: Sequence[int], cache: DS4Cache, return_last_only: bool = True
    ) -> torch.Tensor:
        cfg = self.cfg
        dev = self.device
        T = len(token_ids)
        start_pos = cache.pos
        cache.tokens.extend(int(t) for t in token_ids)
        positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
        pos_long = positions.to(torch.long)

        # Embed & replicate across hc=4 streams; init shifted pre = [1, 0, 0, 0]
        emb = self._embed_tokens(token_ids)  # [T, D]
        h = emb.unsqueeze(1).expand(T, cfg.hc_mult, cfg.hidden_size).clone()
        record_layer("embed", h)
        pre = torch.zeros((T, cfg.hc_mult), dtype=torch.float32, device=dev)
        pre[:, 0] = 1.0

        inv_sqrt_hd = 1.0 / math.sqrt(float(cfg.head_dim))
        inv_sqrt_d = 1.0 / math.sqrt(float(cfg.hidden_size))
        ix_w_scale = 1.0 / math.sqrt(float(cfg.index_head_dim)) / math.sqrt(float(cfg.index_n_heads))
        heads_per_grp = cfg.num_attention_heads // cfg.o_groups

        for il, lay in enumerate(self.layers):
            # 1. Optional Engram n-gram injection (layers 1 & 14)
            if lay.eg_idx >= 0 and self.engram_table.enabled:
                eg_np = self.engram_table.lookup(lay.eg_idx, cache.tokens, start_pos, T)
                eg_x = torch.from_numpy(eg_np).to(device=dev, dtype=torch.float32)
                eg_kv = lay.mods["eg_wkv"](eg_x).reshape(T, cfg.hc_mult + 1, cfg.hidden_size)
                eg_keys = eg_kv[:, : cfg.hc_mult, :]  # [T, 4, D]
                eg_val = eg_kv[:, cfg.hc_mult, :]     # [T, D]
                sh = torch.mean(h * h, dim=-1, keepdim=True)
                sk = torch.mean(eg_keys * eg_keys, dim=-1, keepdim=True)
                sd = torch.sum(h * lay.eg_w.unsqueeze(0) * eg_keys, dim=-1, keepdim=True)
                dot = sd * torch.rsqrt(sh + cfg.rms_norm_eps) * torch.rsqrt(sk + cfg.rms_norm_eps) * inv_sqrt_d
                sq = torch.where(dot >= 0.0, 1.0, -1.0) * torch.sqrt(torch.clamp(torch.abs(dot), min=1e-6))
                gate = torch.sigmoid(sq)
                h = h + gate * eg_val.unsqueeze(1)

            # 2. Attention mHC split & shifted-pre norm
            a_pre, a_post, a_comb = _hc_mix_split(
                h, lay.hca_fn, lay.hca_scale, lay.hca_base, cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps
            )
            x = _hc_pre_norm(h, pre, lay.attn_norm, cfg.rms_norm_eps)

            freqs = self.freqs_comp if lay.ratio > 0 else self.freqs_win

            # 3. Query LoRA & Shared KV window row
            qr = _rms_norm(lay.mods["wq_a"](x), lay.q_norm, cfg.rms_norm_eps)  # [T, q_lora]
            kvr = _rms_norm(lay.mods["wkv"](x), lay.kv_norm, cfg.rms_norm_eps)  # [T, HD]
            kvr = _apply_tail_interleaved_rope(kvr, positions, freqs, cfg.qk_rope_head_dim, inverse=False)
            cache.win_kv[il].index_copy_(0, pos_long, kvr.to(torch.float32))

            # 4. Compressed KV & Indexer (when ratio > 0)
            sel_mask: Optional[torch.Tensor] = None
            if lay.ratio > 0:
                R = lay.ratio
                si = lay.src_idx
                if lay.kv_src:
                    ckr = lay.mods["c_wkv"](x)  # [T, HD]
                    if R == 1:
                        latent = _rms_norm(ckr, lay.c_norm, cfg.rms_norm_eps)
                        g_positions = positions
                        g_idx = pos_long
                        has_new = True
                    else:
                        cgr = lay.mods["c_wgate"](x)  # [T, HD]
                        c_kv_buf = cache.src_c_kv_buf[si]
                        c_sc_buf = cache.src_c_sc_buf[si]
                        assert c_kv_buf is not None and c_sc_buf is not None
                        new_latents = []
                        new_g_ids = []
                        for t_i in range(T):
                            p_cur = start_pos + t_i
                            sl = p_cur % R
                            c_kv_buf[sl] = ckr[t_i]
                            c_sc_buf[sl] = cgr[t_i]
                            if (p_cur + 1) % R == 0:
                                probs = F.softmax(c_sc_buf, dim=0)
                                pooled = torch.sum(c_kv_buf * probs, dim=0, keepdim=True)
                                new_latents.append(_rms_norm(pooled, lay.c_norm, cfg.rms_norm_eps))
                                new_g_ids.append(p_cur // R)
                        has_new = len(new_latents) > 0
                        if has_new:
                            latent = torch.cat(new_latents, dim=0)
                            g_idx = torch.tensor(new_g_ids, dtype=torch.long, device=dev)
                            g_positions = (g_idx * R).to(torch.int32)
                    if has_new:
                        if lay.ix_src and "i_wk" in lay.mods:
                            ik = _rms_norm(lay.mods["i_wk"](latent), lay.ik_norm, cfg.rms_norm_eps)
                            ik = _apply_tail_interleaved_rope(ik, g_positions, freqs, cfg.qk_rope_head_dim, inverse=False)
                            cache.src_ik[si].index_copy_(0, g_idx, ik.to(torch.float32))
                        lat_rope = _apply_tail_interleaved_rope(latent, g_positions, freqs, cfg.qk_rope_head_dim, inverse=False)
                        cache.src_ckv[si].index_copy_(0, g_idx, lat_rope.to(torch.float32))

                # Build valid compressed-KV mask [T, cap] (index_topk=512; for max_ctx<=1024 cap<=1025)
                cap = cache.src_ckv[si].shape[0]
                comp_valid = cache.src_slot_ids[si].unsqueeze(0) < ((positions + 1) // R).unsqueeze(1)  # [T, cap]
                if lay.ix_src and cap > cfg.index_topk:
                    iw = bf16_matmul_f32(x, lay.i_wproj.transpose(-1, -2)) * ix_w_scale
                    iq = lay.mods["i_wq_b"](qr).reshape(T, cfg.index_n_heads, cfg.index_head_dim)
                    iq = _apply_tail_interleaved_rope(iq, positions, freqs, cfg.qk_rope_head_dim, inverse=False)
                    ik_all = cache.src_ik[si]  # [cap, ix_hd]
                    dots = F.relu(bf16_einsum_f32("thd,md->thm", iq, ik_all))
                    ix_sc = (dots * iw.unsqueeze(-1)).sum(dim=1)
                    ix_sc = torch.where(comp_valid, ix_sc, torch.full_like(ix_sc, -1e30))
                    _, top_m = torch.topk(ix_sc, k=cfg.index_topk, dim=-1)
                    sel_mask = torch.zeros_like(comp_valid)
                    sel_mask.scatter_(1, top_m, True)
                    sel_mask = sel_mask & comp_valid
                    cache.last_sel_mask = sel_mask
                elif lay.ix_src:
                    sel_mask = comp_valid
                    cache.last_sel_mask = sel_mask
                else:
                    sel_mask = cache.last_sel_mask if (cache.last_sel_mask is not None and cache.last_sel_mask.shape[1] == cap) else comp_valid

            # 5. Sparse/Window Shared-KV Attention with learned sinks
            q = lay.mods["wq_b"](qr).reshape(T, cfg.num_attention_heads, cfg.head_dim)
            q = _apply_tail_interleaved_rope(q, positions, freqs, cfg.qk_rope_head_dim, inverse=False)
            q_bf = q.to(torch.float32)

            win_kv = cache.win_kv[il]  # [max_ctx, HD] bf16
            win_valid = (cache.slot_ids.unsqueeze(0) <= positions.unsqueeze(1)) & (
                cache.slot_ids.unsqueeze(0) >= (positions - (cfg.sliding_window - 1)).unsqueeze(1)
            )  # [T, max_ctx]
            win_logits = bf16_einsum_f32("thd,md->thm", q_bf, win_kv) * inv_sqrt_hd
            win_logits = torch.where(win_valid.unsqueeze(1), win_logits, torch.full_like(win_logits, -1e30))

            if lay.ratio > 0 and sel_mask is not None:
                ckv = cache.src_ckv[lay.src_idx]  # [cap, HD] bf16
                comp_logits = bf16_einsum_f32("thd,md->thm", q_bf, ckv) * inv_sqrt_hd
                comp_logits = torch.where(sel_mask.unsqueeze(1), comp_logits, torch.full_like(comp_logits, -1e30))
                all_logits = torch.cat([win_logits, comp_logits], dim=-1)  # [T, H, max_ctx + cap]
                all_kv = torch.cat([win_kv, ckv], dim=0)
            else:
                all_logits = win_logits
                all_kv = win_kv

            sink = lay.sink.view(1, cfg.num_attention_heads, 1)  # [1, H, 1]
            m_max = torch.maximum(all_logits.max(dim=-1, keepdim=True).values, sink)
            exp_l = torch.exp(all_logits - m_max)
            den = exp_l.sum(dim=-1, keepdim=True) + torch.exp(sink - m_max)
            probs = exp_l / den
            o = bf16_einsum_f32("thm,md->thd", probs, all_kv)  # [T, H, HD]

            # 6. Inverse RoPE on output rotary tail + 8-group wo_a + wo_b
            o = _apply_tail_interleaved_rope(o, positions, freqs, cfg.qk_rope_head_dim, inverse=True)
            oa_parts = []
            for gi in range(cfg.o_groups):
                og_in = o[:, gi * heads_per_grp : (gi + 1) * heads_per_grp, :].reshape(T, heads_per_grp * cfg.head_dim)
                oa_parts.append(lay.mods[f"wo_a_{gi}"](og_in))
            oa = torch.cat(oa_parts, dim=-1)  # [T, o_groups * o_lora]
            attn_out = lay.mods["wo_b"](oa)   # [T, D]

            h = _hc_post(attn_out, h, a_post, a_comb)

            # 7. FFN mHC split & shifted-pre norm (uses a_pre!)
            f_pre, f_post, f_comb = _hc_mix_split(
                h, lay.hcf_fn, lay.hcf_scale, lay.hcf_base, cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps
            )
            x_ff = _hc_pre_norm(h, a_pre, lay.ffn_norm, cfg.rms_norm_eps)

            # 8. Shared expert
            sh_g = lay.mods["s1"](x_ff)
            sh_u = lay.mods["s3"](x_ff)
            sh_out = lay.mods["s2"](_swiglu_clamped(sh_g, sh_u, cfg.swiglu_limit))

            # 9. sqrt-softplus biased top-6/384 router + 3-tier TpuSyncExpertPool
            r_logits = bf16_matmul_f32(x_ff, lay.gate_w.transpose(-1, -2))  # [T, 384] f32
            sp = F.softplus(r_logits, beta=1.0, threshold=20.0)
            sc = torch.sqrt(sp)
            bs = sc + lay.gate_bias.unsqueeze(0)
            _, top_idx = torch.topk(bs, k=cfg.num_experts_per_tok, dim=-1)  # [T, 6]
            top_sc = torch.gather(sc, dim=-1, index=top_idx)
            top_w = (top_sc / (top_sc.sum(dim=-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor

            top_idx_np = top_idx.cpu().numpy()
            routed_parts = []
            step_t = max(1, min(T, max(1, self.expert_pool.hbm_slots // cfg.num_experts_per_tok)))
            for t0 in range(0, T, step_t):
                t1 = min(T, t0 + step_t)
                all_gids = [
                    self.expert_pool.global_id(il, int(e))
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
                        swiglu_limit=cfg.swiglu_limit,
                    )
                )
            routed_out = routed_parts[0] if len(routed_parts) == 1 else torch.cat(routed_parts, dim=0)

            h = _hc_post(sh_out + routed_out, h, f_post, f_comb)
            pre = f_pre
            record_layer(f"layer.{il:02d}", h)

        # Final head: hc_pre_norm(h[-1], pre[-1], final_norm) -> lm_head
        if return_last_only:
            last_x = _hc_pre_norm(h[-1:], pre[-1:], self.final_norm, cfg.rms_norm_eps)
        else:
            last_x = _hc_pre_norm(h, pre, self.final_norm, cfg.rms_norm_eps)
        logits = self.lm_head(last_x)
        cache.pos = start_pos + T
        return logits

    @classmethod
    def from_gguf(
        cls,
        model_path: str | Path,
        *,
        engram_path: Optional[str | Path] = None,
        hbm_expert_gb: float = 6.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "DeepSeekV41Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        p_path = Path(model_path)
        reader = GgufModelReader(p_path, load_tokenizer_meta=False)
        cfg = DeepSeekV41Config.from_gguf(reader)

        # Auto-discover sibling Engram GGUF if not explicitly provided
        engram_reader: Optional[GgufModelReader] = None
        if engram_path is not None:
            engram_reader = GgufModelReader(engram_path, load_tokenizer_meta=False)
        elif cfg.engram_layers:
            base_dir = p_path.parent if p_path.is_file() else p_path
            cands = sorted(base_dir.glob("*Engram*.gguf")) + sorted(base_dir.glob("*engram*.gguf"))
            if not cands:
                cands = sorted((base_dir / "Engram").glob("*.gguf")) if (base_dir / "Engram").is_dir() else []
            if cands:
                engram_reader = GgufModelReader(cands[0], load_tokenizer_meta=False)

        engram_table = DS4EngramTable(reader, engram_reader, cfg)

        layout = qwen4_expert_layout(cfg.hidden_size, cfg.moe_intermediate_size)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_hidden_layers * cfg.n_routed_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading DeepSeek-V4.1-Flash-1214 from {p_path} on {dev} "
            f"(L={cfg.num_hidden_layers}, E={cfg.n_routed_experts}xtop-{cfg.num_experts_per_tok}, "
            f"INT4-g64 slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)}/{total_experts}, "
            f"engram={'ON' if engram_table.enabled else 'OFF'})",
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

        def load_i4(name: str) -> Int4G64Lin:
            p_np, s_np = reader.get_int4_g64(name)
            return _make_i4(p_np, s_np)

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.bfloat16)

        final_norm = load_f32("output_norm.weight").reshape(-1)
        lm_head = load_i4("output.weight")

        freqs_win = torch.from_numpy(
            _rope_freqs_np(cfg.qk_rope_head_dim, 0, cfg.rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow)
        ).to(device=dev, dtype=torch.float32)
        freqs_comp = torch.from_numpy(
            _rope_freqs_np(
                cfg.qk_rope_head_dim, cfg.rope_orig_ctx, cfg.compress_rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow
            )
        ).to(device=dev, dtype=torch.float32)

        kv_src_set = set(cfg.kv_source_layers)
        ix_src_set = set(cfg.index_source_layers)
        eg_map = {lid: i for i, lid in enumerate(cfg.engram_layers)}

        src_ratios: List[int] = []
        last_src = -1
        layers: List[DS4Layer] = []

        for il in range(cfg.num_hidden_layers):
            b = f"blk.{il}."
            ratio = cfg.compress_ratios[il]
            is_kv_src = il in kv_src_set
            is_ix_src = il in ix_src_set
            if is_kv_src:
                src_ratios.append(ratio)
                last_src = len(src_ratios) - 1
            src_idx = last_src if ratio > 0 else -1
            eg_idx = eg_map.get(il, -1)

            mods = nn.ModuleDict()
            bufs: Dict[str, torch.Tensor] = {}

            bufs["attn_norm"] = load_f32(f"{b}attn_norm.weight").reshape(-1)
            bufs["ffn_norm"] = load_f32(f"{b}ffn_norm.weight").reshape(-1)
            bufs["q_norm"] = load_f32(f"{b}attn_q_a_norm.weight").reshape(-1)
            bufs["kv_norm"] = load_f32(f"{b}attn_kv_a_norm.weight").reshape(-1)
            bufs["sink"] = load_f32(f"{b}attn_sinks.weight").reshape(cfg.num_attention_heads)

            n_mix = (2 + cfg.hc_mult) * cfg.hc_mult
            bufs["hca_fn"] = load_f32(f"{b}hc_attn_fn.weight").reshape(n_mix, cfg.hc_mult * cfg.hidden_size)
            bufs["hca_scale"] = load_f32(f"{b}hc_attn_scale.weight").reshape(-1)
            bufs["hca_base"] = load_f32(f"{b}hc_attn_base.weight").reshape(-1)
            bufs["hcf_fn"] = load_f32(f"{b}hc_ffn_fn.weight").reshape(n_mix, cfg.hc_mult * cfg.hidden_size)
            bufs["hcf_scale"] = load_f32(f"{b}hc_ffn_scale.weight").reshape(-1)
            bufs["hcf_base"] = load_f32(f"{b}hc_ffn_base.weight").reshape(-1)

            mods["wq_a"] = load_i4(f"{b}attn_q_a.weight")
            mods["wq_b"] = load_i4(f"{b}attn_q_b.weight")
            mods["wkv"] = load_i4(f"{b}attn_kv.weight")
            mods["wo_b"] = load_i4(f"{b}attn_output_b.weight")

            # Slice attn_output_a.weight into o_groups groups of [o_lora, (H//o_groups)*HD]
            oa_ent = reader.tensors[f"{b}attn_output_a.weight"]
            oa_cols = int(oa_ent.dims[0])
            oa_rows_total = int(np.prod(oa_ent.dims[1:]))
            oa_rows_grp = oa_rows_total // cfg.o_groups
            oa_raw = reader.get_raw_bytes(f"{b}attn_output_a.weight")
            grp_bytes = oa_raw.size // cfg.o_groups
            from siphon.gguf_io import dequant_raw_to_int4_g64

            for gi in range(cfg.o_groups):
                gp, gs = dequant_raw_to_int4_g64(
                    oa_raw[gi * grp_bytes : (gi + 1) * grp_bytes], oa_ent.qtype, oa_rows_grp, oa_cols
                )
                mods[f"wo_a_{gi}"] = _make_i4(gp, gs)

            if is_kv_src:
                mods["c_wkv"] = load_i4(f"{b}attn_compressor_kv.weight")
                bufs["c_norm"] = load_f32(f"{b}attn_compressor_norm.weight").reshape(-1)
                if ratio > 1:
                    mods["c_wgate"] = load_i4(f"{b}attn_compressor_gate.weight")

            if is_ix_src:
                mods["i_wq_b"] = load_i4(f"{b}indexer.attn_q_b.weight")
                bufs["i_wproj"] = load_bf16(f"{b}indexer.proj.weight").reshape(cfg.index_n_heads, cfg.hidden_size)
                if is_kv_src:
                    mods["i_wk"] = load_i4(f"{b}indexer.attn_k.weight")
                    bufs["ik_norm"] = load_f32(f"{b}indexer.k_norm.weight").reshape(-1)

            if eg_idx >= 0 and engram_table.enabled:
                wkv_name = f"{b}engram_kv.weight" if reader.has_tensor(f"{b}engram_kv.weight") else f"{b}engram_wkv.weight"
                mods["eg_wkv"] = load_i4(wkv_name)
                if reader.has_tensor(f"{b}engram_gate.weight"):
                    bufs["eg_w"] = load_f32(f"{b}engram_gate.weight").reshape(cfg.hc_mult, cfg.hidden_size)
                else:
                    qw = load_f32(f"{b}engram_q.weight").reshape(cfg.hc_mult, cfg.hidden_size)
                    kw = load_f32(f"{b}engram_k.weight").reshape(cfg.hc_mult, cfg.hidden_size)
                    bufs["eg_w"] = qw * kw

            bufs["gate_w"] = load_f32(f"{b}ffn_gate_inp.weight").reshape(cfg.n_routed_experts, cfg.hidden_size)
            bufs["gate_bias"] = load_f32(f"{b}exp_probs_b.bias").reshape(cfg.n_routed_experts)
            mods["s1"] = load_i4(f"{b}ffn_gate_shexp.weight")
            mods["s3"] = load_i4(f"{b}ffn_up_shexp.weight")
            mods["s2"] = load_i4(f"{b}ffn_down_shexp.weight")

            layers.append(DS4Layer(il, ratio, is_kv_src, is_ix_src, src_idx, eg_idx, mods, bufs))
            if (il + 1) % 10 == 0 or il == cfg.num_hidden_layers - 1:
                print(f"[siphon/torch]   loaded DeepSeek-V4.1 INT4-g64 dense trunk layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        # On-demand Tier-3 GGUF expert loader (0 GiB extra slab disk!)
        def _load_ds4_expert(gid: int) -> np.ndarray:
            il = gid // cfg.n_routed_experts
            e = gid % cfg.n_routed_experts
            b = f"blk.{il}."
            return reader.pack_single_expert_int4_g64(
                f"{b}ffn_gate_exps.weight",
                f"{b}ffn_up_exps.weight",
                f"{b}ffn_down_exps.weight",
                e,
                layout,
            )

        pool = TpuSyncExpertPool(
            num_layers=cfg.num_hidden_layers,
            num_experts_per_layer=cfg.n_routed_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"ds4_{p_path.stem[:20]}",
            on_demand_loader=_load_ds4_expert,
            ssd_loader_workers=8,
            device=dev,
        )
        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 64))))
        sync_device(dev)
        print(
            f"[siphon/torch] DeepSeek-V4.1-Flash-1214 ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            reader=reader,
            final_norm=final_norm,
            lm_head=lm_head,
            layers=layers,
            src_ratios=src_ratios,
            freqs_win=freqs_win,
            freqs_comp=freqs_comp,
            expert_pool=pool,
            expert_layout=layout,
            engram_table=engram_table,
            device=dev,
        )
