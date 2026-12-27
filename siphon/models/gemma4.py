"""Google Gemma 4 31B (`gemma4` / `gemma4_text`) dense inference model on TorchTPU + google/tpu-sync.

Faithfully implements HuggingFace Transformers `Gemma4ForConditionalGeneration` text trunk
(`google/gemma-4-31B-it` safetensors AND `unsloth/gemma-4-31B-it-GGUF`) on Cloud TPU v5e-1 (16 GiB HBM):
  - 60 layers: 50 sliding-window attention (SWA-1024, head_dim=256, 16 KV heads, theta=10k)
    interleaved 5:1 with 10 full global attention (head_dim=512, 4 KV heads, attention_k_eq_v=True,
    proportional RoPE partial_rotary_factor=0.25, theta=1e6)
  - Direct RMSNorm (`x * w`, NOT `1 + w`), QK-norm, weightless V-norm, unit attention scaling (`1.0`),
    4-norm residual blocks + per-layer `layer_scalar`
  - Compact TPU-tile-dense 2D INT4-g64 attention trunk (~4.8 GiB HBM) + tied chunked INT4-g64
    `embed_tokens` / `lm_head` (~0.75 GiB HBM, `sqrt(hidden_size)` embed scale, `30.0` logit softcap)
  - 60-layer Dense GeGLU FFN (`21504 x 5376`, `gelu_pytorch_tanh`) sliced into 6 slabs/layer
    (360 slabs = 11.05 GiB total in Tier-2 `/dev/shm`, ~56% hot in Tier-1 HBM via `tpu-sync-torch`
    with MRU eviction to prevent sequential scan thrashing)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siphon.gguf_io import GgufModelReader
from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    can_use_colmajor_pair,
    dequant_pair_int4_g64_blobs,
    fetch_single_blob,
    pack_int4_g64_colmajor_matrix,
    pack_pair_int4_g64_prequant,
    pair_int4_g64_layout,
    quantize_int4_g64_np,
)
from siphon.safetensors_io import SafetensorsModelReader
from siphon.parity import record_layer
from siphon.tpu_sync_pool import (
    TpuSyncExpertPool,
    build_interleaved_slab_schedule,
    get_device,
    sync_device,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Gemma4Config:
    vocab_size: int = 262144
    hidden_size: int = 5376
    intermediate_size: int = 21504
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    num_key_value_heads: int = 16
    num_global_key_value_heads: int = 4
    head_dim: int = 256
    global_head_dim: int = 512
    sliding_window: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta_swa: float = 10000.0
    rope_theta_full: float = 1000000.0
    partial_rotary_factor_full: float = 0.25
    attention_k_eq_v: bool = True
    final_logit_softcapping: float = 30.0
    tie_word_embeddings: bool = True
    eos_token_id: int = 1
    layer_types: Tuple[str, ...] = ()
    ffn_slices: int = 6

    @property
    def is_swa(self) -> Tuple[bool, ...]:
        if self.layer_types:
            return tuple(t == "sliding_attention" for t in self.layer_types)
        return tuple(((i + 1) % 6) != 0 for i in range(self.num_hidden_layers))

    @staticmethod
    def _pick_ffn_slices(inter: int) -> int:
        for d in (6, 4, 2, 1):
            if inter % d == 0 and (inter // d) % 64 == 0:
                return d
        return 1

    @classmethod
    def from_dict(cls, raw: dict) -> "Gemma4Config":
        tc = raw.get("text_config", raw)
        n_layers = int(tc.get("num_hidden_layers", 60))
        inter = int(tc.get("intermediate_size", 21504))
        lt = tuple(str(x) for x in tc.get("layer_types", ()))
        if not lt:
            lt = tuple("full_attention" if ((i + 1) % 6 == 0) else "sliding_attention" for i in range(n_layers))
        rp = tc.get("rope_parameters", {}) or {}
        rp_swa = rp.get("sliding_attention", {}) or {}
        rp_full = rp.get("full_attention", {}) or {}
        eos_raw = tc.get("eos_token_id", raw.get("eos_token_id", 1))
        if isinstance(eos_raw, (list, tuple)):
            eos_id = int(eos_raw[0]) if eos_raw else 1
        else:
            eos_id = int(eos_raw)
        return cls(
            vocab_size=int(tc.get("vocab_size", 262144)),
            hidden_size=int(tc.get("hidden_size", 5376)),
            intermediate_size=inter,
            num_hidden_layers=n_layers,
            num_attention_heads=int(tc.get("num_attention_heads", 32)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 16)),
            num_global_key_value_heads=int(tc.get("num_global_key_value_heads", 4)),
            head_dim=int(tc.get("head_dim", 256)),
            global_head_dim=int(tc.get("global_head_dim", 512)),
            sliding_window=int(tc.get("sliding_window", 1024)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta_swa=float(rp_swa.get("rope_theta", 10000.0)),
            rope_theta_full=float(rp_full.get("rope_theta", 1000000.0)),
            partial_rotary_factor_full=float(rp_full.get("partial_rotary_factor", 0.25)),
            attention_k_eq_v=bool(tc.get("attention_k_eq_v", True)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0) or 0.0),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))),
            eos_token_id=eos_id,
            layer_types=lt,
            ffn_slices=cls._pick_ffn_slices(inter),
        )

    @classmethod
    def from_gguf(cls, reader: GgufModelReader) -> "Gemma4Config":
        arch = reader.arch or "gemma4"
        m = reader.meta

        def ga(keys: Sequence[str], default):
            for k in keys:
                fk = f"{arch}.{k}"
                if fk in m:
                    return m[fk]
                if k in m:
                    return m[k]
            return default

        n_layers = int(ga(["block_count"], 60))
        hidden = int(ga(["embedding_length"], 5376))
        ff_raw = ga(["feed_forward_length"], 21504)
        inter = int(ff_raw[0]) if isinstance(ff_raw, (list, tuple, np.ndarray)) else int(ff_raw)
        n_heads = int(ga(["attention.head_count"], 32))

        swa_pat = ga(["attention.sliding_window_pattern"], None)
        if isinstance(swa_pat, (list, tuple, np.ndarray)) and len(swa_pat) == n_layers:
            lt = tuple("sliding_attention" if bool(v) else "full_attention" for v in swa_pat)
        else:
            lt = tuple("full_attention" if ((i + 1) % 6 == 0) else "sliding_attention" for i in range(n_layers))

        kv_raw = ga(["attention.head_count_kv"], 16)
        if isinstance(kv_raw, (list, tuple, np.ndarray)) and len(kv_raw) == n_layers:
            kv_swa = next((int(kv_raw[i]) for i, t in enumerate(lt) if t == "sliding_attention"), 16)
            kv_full = next((int(kv_raw[i]) for i, t in enumerate(lt) if t == "full_attention"), 4)
        else:
            kv_swa = int(kv_raw)
            kv_full = kv_swa

        hd_full = int(ga(["attention.key_length"], 512))
        hd_swa = int(ga(["attention.key_length_swa"], hd_full))
        swa_win = int(ga(["attention.sliding_window"], 1024))
        rms_eps = float(ga(["attention.layer_norm_rms_epsilon"], 1e-6))
        softcap = float(ga(["final_logit_softcapping"], 30.0) or 0.0)
        theta_full = float(ga(["rope.freq_base"], 1000000.0))
        theta_swa = float(ga(["rope.freq_base_swa"], 10000.0))

        # Infer partial_rotary_factor_full from rope_freqs.weight if present (1.0 vs 1e30)
        prf_full = 0.25
        if reader.has_tensor("rope_freqs.weight"):
            rf = reader.get_f32("rope_freqs.weight").reshape(-1)
            n_rot = int(np.sum(rf < 1e10))
            if rf.size > 0 and n_rot > 0:
                prf_full = float(2 * n_rot) / float(hd_full)

        # Infer attention_k_eq_v from whether full-attention layers omit attn_v.weight
        first_full = next((i for i, t in enumerate(lt) if t == "full_attention"), -1)
        k_eq_v = (first_full >= 0) and (not reader.has_tensor(f"blk.{first_full}.attn_v.weight"))

        emb_ent = reader.tensors["token_embd.weight"]
        vocab = int(emb_ent.dims[1]) if len(emb_ent.dims) >= 2 else 262144
        eos_id = int(m.get("tokenizer.ggml.eos_token_id", 1))
        tie_emb = not reader.has_tensor("output.weight")

        return cls(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=kv_swa,
            num_global_key_value_heads=kv_full,
            head_dim=hd_swa,
            global_head_dim=hd_full,
            sliding_window=swa_win,
            rms_norm_eps=rms_eps,
            rope_theta_swa=theta_swa,
            rope_theta_full=theta_full,
            partial_rotary_factor_full=prf_full,
            attention_k_eq_v=k_eq_v,
            final_logit_softcapping=softcap,
            tie_word_embeddings=tie_emb,
            eos_token_id=eos_id,
            layer_types=lt,
            ffn_slices=cls._pick_ffn_slices(inter),
        )


# ---------------------------------------------------------------------------
# Tile-dense 2D INT4-g64 linear + tied chunked embed/lm_head + math helpers
# ---------------------------------------------------------------------------

class Int4G64Lin(nn.Module):
    """Compact INT4-g64 linear stored as TPU-tile-dense 2D int32 + 2D bf16 (0.5625 B/param)."""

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


class TiedInt4G64EmbedHead(nn.Module):
    """Tied INT4-g64 `embed_tokens` + chunked / Pallas VMEM col-major `lm_head` (~0.75 GiB HBM)."""

    def __init__(
        self,
        packed_i32: torch.Tensor,
        scales_bf16: torch.Tensor,
        vocab_size: int,
        hidden_size: int,
        lm_chunk_rows: int = 32768,
        p_cm: Optional[torch.Tensor] = None,
        s_cm: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.register_buffer("p", packed_i32, persistent=False)   # [V, D // 8] int32 (or empty if p_cm used)
        self.register_buffer("s", scales_bf16, persistent=False)  # [V, D // 64] bf16 (or empty if s_cm used)
        if p_cm is not None and s_cm is not None:
            self.register_buffer("p_cm", p_cm, persistent=False)  # [D // 8, V] int32
            self.register_buffer("s_cm", s_cm, persistent=False)  # [ks_pad, V] int32
        else:
            self.p_cm = None
            self.s_cm = None
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed_scale = math.sqrt(float(hidden_size))
        self.lm_chunk_rows = lm_chunk_rows

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.p_cm is not None and self.s_cm is not None:
            p_tok = self.p_cm.index_select(1, ids).t().contiguous().view(torch.uint8)  # [T, D // 2]
            ks = self.hidden_size // 128
            s_tok = self.s_cm[:ks].index_select(1, ids).t().contiguous().view(torch.bfloat16)  # [T, D // 64]
        else:
            p_tok = self.p.index_select(0, ids).view(torch.uint8)  # [T, D // 2]
            s_tok = self.s.index_select(0, ids)                    # [T, D // 64] bf16
        lo = (p_tok & 0x0F).to(torch.int8) - 8
        hi = ((p_tok >> 4) & 0x0F).to(torch.int8) - 8
        w = (
            torch.stack([lo, hi], dim=-1)
            .reshape(ids.shape[0], self.hidden_size // 64, 64)
            .to(torch.bfloat16)
            * s_tok.unsqueeze(-1)
        ).reshape(ids.shape[0], self.hidden_size)
        return w.to(torch.float32) * self.embed_scale

    def lm_head(self, x: torch.Tensor) -> torch.Tensor:
        from siphon.kernels import int4_g64_linear_fast, is_fast_mode, pallas_int4_g64_colmajor_linear_fast

        if is_fast_mode() and x.device.type == "tpu":
            if self.p_cm is not None and self.s_cm is not None:
                pal = pallas_int4_g64_colmajor_linear_fast(x, self.p_cm, self.s_cm, self.vocab_size, self.hidden_size)
                if pal is not None:
                    return pal
            return int4_g64_linear_fast(x, self.p, self.s, self.vocab_size, self.hidden_size)
        x_b = x.to(torch.float32)
        parts = []
        V = self.vocab_size
        D = self.hidden_size
        step = self.lm_chunk_rows
        for r0 in range(0, V, step):
            r1 = min(V, r0 + step)
            nr = r1 - r0
            p_u8 = self.p[r0:r1].view(torch.uint8)
            s_c = self.s[r0:r1]
            lo = (p_u8 & 0x0F).to(torch.int8) - 8
            hi = ((p_u8 >> 4) & 0x0F).to(torch.int8) - 8
            w = (
                torch.stack([lo, hi], dim=-1)
                .reshape(nr, D // 64, 64)
                .to(torch.bfloat16)
                * s_c.unsqueeze(-1)
            ).reshape(nr, D)
            parts.append(bf16_matmul_f32(x_b, w.transpose(-1, -2)))
            del p_u8, s_c, lo, hi, w
            if x.device.type == "tpu" and r1 < V:
                torch.accelerator.synchronize()
        return torch.cat(parts, dim=-1)


def _rms_norm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    """Gemma 4 RMSNorm: direct `x * w` (NOT `1 + w`), or weightless when `w is None`."""
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    y = xf * inv
    return y * w.to(torch.float32) if w is not None else y


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def _apply_rope_half(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE (supports proportional partial RoPE via trailing zero inv_freq)."""
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, hd // 2]
    emb = torch.cat([freqs, freqs], dim=-1)                                    # [T, hd]
    cos = torch.cos(emb).unsqueeze(1)                                          # [T, 1, hd]
    sin = torch.sin(emb).unsqueeze(1)
    xf = x.to(torch.float32)
    return (xf * cos) + (_rotate_half(xf) * sin)


def _make_inv_freq_swa(head_dim: int, theta: float) -> np.ndarray:
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    return (1.0 / (theta ** (idx / float(head_dim)))).astype(np.float32)


def _make_inv_freq_proportional(head_dim: int, theta: float, partial_rotary_factor: float) -> np.ndarray:
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    idx = np.arange(0, 2 * rope_angles, 2, dtype=np.float64)
    rot = (1.0 / (theta ** (idx / float(head_dim)))).astype(np.float32)
    nope = head_dim // 2 - rope_angles
    if nope > 0:
        return np.concatenate([rot, np.zeros((nope,), dtype=np.float32)], axis=0)
    return rot


def _pack_ffn_slice_int4_g64(
    gate_p: np.ndarray,
    gate_s: np.ndarray,
    up_p: np.ndarray,
    up_s: np.ndarray,
    dn_p: np.ndarray,
    dn_s: np.ndarray,
    layout: dict,
) -> np.ndarray:
    """Pack one FFN slice (gate+up concatenated [2*slice_i, D], down [D, slice_i]) into int32 [rows, cols]."""
    gu_p = np.concatenate([gate_p, up_p], axis=0)
    gu_s = np.concatenate([gate_s, up_s], axis=0)
    return pack_pair_int4_g64_prequant(gu_p, gu_s, dn_p, dn_s, layout)


# ---------------------------------------------------------------------------
# Layer & Cache structures
# ---------------------------------------------------------------------------

class Gemma4LayerTrunk(nn.Module):
    def __init__(
        self,
        is_swa: bool,
        head_dim: int,
        n_kv: int,
        wq: Optional[Int4G64Lin],
        wk: Optional[Int4G64Lin],
        wv: Optional[Int4G64Lin],
        wo: Optional[Int4G64Lin],
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        input_layernorm: torch.Tensor,
        post_attention_layernorm: torch.Tensor,
        pre_feedforward_layernorm: torch.Tensor,
        post_feedforward_layernorm: torch.Tensor,
        layer_scalar: torch.Tensor,
        *,
        has_wv: Optional[bool] = None,
        wqkv_p_cm: Optional[torch.Tensor] = None,
        wqkv_s_cm: Optional[torch.Tensor] = None,
        wo_p_cm: Optional[torch.Tensor] = None,
        wo_s_cm: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.is_swa = is_swa
        self.head_dim = head_dim
        self.n_kv = n_kv
        self.has_wv = (wv is not None) if has_wv is None else bool(has_wv)
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        if wqkv_p_cm is not None and wqkv_s_cm is not None:
            self.register_buffer("wqkv_p_cm", wqkv_p_cm, persistent=False)
            self.register_buffer("wqkv_s_cm", wqkv_s_cm, persistent=False)
        else:
            self.wqkv_p_cm = None
            self.wqkv_s_cm = None
        if wo_p_cm is not None and wo_s_cm is not None:
            self.register_buffer("wo_p_cm", wo_p_cm, persistent=False)
            self.register_buffer("wo_s_cm", wo_s_cm, persistent=False)
        else:
            self.wo_p_cm = None
            self.wo_s_cm = None
        self.register_buffer("q_norm", q_norm, persistent=False)
        self.register_buffer("k_norm", k_norm, persistent=False)
        self.register_buffer("input_layernorm", input_layernorm, persistent=False)
        self.register_buffer("post_attention_layernorm", post_attention_layernorm, persistent=False)
        self.register_buffer("pre_feedforward_layernorm", pre_feedforward_layernorm, persistent=False)
        self.register_buffer("post_feedforward_layernorm", post_feedforward_layernorm, persistent=False)
        self.register_buffer("layer_scalar", layer_scalar, persistent=False)


@dataclass
class Gemma4Cache:
    max_ctx: int
    kv_k: List[torch.Tensor]  # per layer: [cap, n_kv, hd] (int8 for fast SWA, bf16 for fast Full, f32 for parity)
    kv_v: List[torch.Tensor]
    kv_k_scale: List[torch.Tensor]  # [cap, n_kv, 1] bf16 for int8 SWA; dummy [1] otherwise
    kv_v_scale: List[torch.Tensor]
    slot_ids_swa: torch.Tensor
    slot_ids_full: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(
        cls,
        cfg: Gemma4Config,
        max_ctx: int = 2048,
        device: Optional[torch.device] = None,
        *,
        int8_swa_kv: bool = False,
    ) -> "Gemma4Cache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        fast_tpu = is_fast_mode() and dev.type == "tpu"
        ks, vs, k_scales, v_scales = [], [], [], []
        dummy_s = torch.ones((1,), dtype=torch.bfloat16, device=dev)
        for is_swa in cfg.is_swa:
            cap = cfg.sliding_window if is_swa else max_ctx
            n_kv = cfg.num_key_value_heads if is_swa else cfg.num_global_key_value_heads
            hd = cfg.head_dim if is_swa else cfg.global_head_dim
            if fast_tpu and int8_swa_kv and is_swa:
                # INT8 per-vector quantized SWA KV cache halves 50-layer SWA KV HBM (0.78 -> 0.39 GiB)!
                ks.append(torch.zeros((cap, n_kv, hd), dtype=torch.int8, device=dev))
                vs.append(torch.zeros((cap, n_kv, hd), dtype=torch.int8, device=dev))
                k_scales.append(torch.zeros((cap, n_kv, 1), dtype=torch.bfloat16, device=dev))
                v_scales.append(torch.zeros((cap, n_kv, 1), dtype=torch.bfloat16, device=dev))
            else:
                kv_dtype = torch.bfloat16 if fast_tpu else torch.float32
                ks.append(torch.zeros((cap, n_kv, hd), dtype=kv_dtype, device=dev))
                vs.append(torch.zeros((cap, n_kv, hd), dtype=kv_dtype, device=dev))
                k_scales.append(dummy_s)
                v_scales.append(dummy_s)
        return cls(
            max_ctx=max_ctx,
            kv_k=ks,
            kv_v=vs,
            kv_k_scale=k_scales,
            kv_v_scale=v_scales,
            slot_ids_swa=torch.arange(cfg.sliding_window, dtype=torch.long, device=dev),
            slot_ids_full=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


# ---------------------------------------------------------------------------
# Full Gemma 4 31B Model
# ---------------------------------------------------------------------------

class Gemma4Model(nn.Module):
    """Gemma 4 31B dense model on TorchTPU + 3-tier `tpu-sync-torch` (MRU FFN slab streaming)."""

    def __init__(
        self,
        cfg: Gemma4Config,
        embed_head: TiedInt4G64EmbedHead,
        lm_head_separate: Optional[TiedInt4G64EmbedHead],
        final_norm: torch.Tensor,
        inv_freq_swa: torch.Tensor,
        inv_freq_full: torch.Tensor,
        layers: List[Gemma4LayerTrunk],
        expert_pool: TpuSyncExpertPool,
        slice_layout: dict,
        slab_schedule: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else final_norm.device
        self.embed_head = embed_head
        self.lm_head_separate = lm_head_separate
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.register_buffer("inv_freq_swa", inv_freq_swa, persistent=False)
        self.register_buffer("inv_freq_full", inv_freq_full, persistent=False)
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.slice_layout = slice_layout
        self.slab_schedule = slab_schedule

    def create_cache(self, max_ctx: int = 2048) -> Gemma4Cache:
        from siphon.kernels import is_fast_mode

        use_int8_swa = bool(
            is_fast_mode()
            and self.device.type == "tpu"
            and len(self.layers) > 0
            and self.layers[0].wqkv_p_cm is not None
        )
        return Gemma4Cache.create(self.cfg, max_ctx=max_ctx, device=self.device, int8_swa_kv=use_int8_swa)

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Gemma4Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids = torch.tensor([int(t) for t in token_ids], dtype=torch.long, device=self.device)
        T = int(ids.shape[0])
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg
        D = cfg.hidden_size
        n_head = cfg.num_attention_heads
        slice_i = cfg.intermediate_size // cfg.ffn_slices
        lay = self.slice_layout
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        x = self.embed_head.embed(ids)  # [T, D] f32, scaled by sqrt(D)
        record_layer("embed", x)

        from siphon.kernels import (
            eval_int4_g64_dense_slabs_fast,
            gemma4_attn_post_ffn_prep_fast,
            gemma4_attn_qkv_rope_fast,
            gemma4_decode_attn_fast,
            gemma4_decode_ffn_fast,
            gemma4_decode_layer_fast,
            gemma4_ffn_post_fast,
            gemma4_prefill_attn_cm_fast,
            is_fast_mode,
            sdpa_gqa_cached_fast,
        )

        use_fast_slabs = is_fast_mode() and self.device.type == "tpu"
        sched = self.slab_schedule if use_fast_slabs else None
        use_pallas_cm_attn = use_fast_slabs and len(self.layers) > 0 and self.layers[0].wqkv_p_cm is not None

        if sched is not None and use_pallas_cm_attn:
            stream_layers: List[int] = sched["stream_layers"]
            stream_pos: dict = sched["stream_pos"]
            stream_gids: dict = sched["stream_gids"]
            stream_dst_slots: dict = sched["stream_dst_slots"]
            pinned_per_layer: List[int] = sched["pinned_per_layer"]
            layer_slots_t: List[torch.Tensor] = sched["layer_slots_t"]
            ring_size: int = int(sched.get("ring_size", 2))

            pending_pf = None
            if stream_layers:
                il0 = stream_layers[0]
                pending_pf = self.expert_pool.prefetch_direct_async(stream_gids[il0], stream_dst_slots[il0])

            for il in range(cfg.num_hidden_layers):
                layer: Gemma4LayerTrunk = self.layers[il]
                inv_f = self.inv_freq_swa if layer.is_swa else self.inv_freq_full
                k_cache, v_cache = cache.kv_k[il], cache.kv_v[il]
                k_scale, v_scale = cache.kv_k_scale[il], cache.kv_v_scale[il]
                slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
                is_stream = il in stream_pos
                p_hits = pinned_per_layer[il]
                if p_hits > 0:
                    self.expert_pool.record_pinned_hits(p_hits)

                if T == 1 and not is_stream:
                    # Permanently HBM-resident layer: 1 fused single-graph whole-layer decode!
                    out_x = gemma4_decode_layer_fast(
                        x, layer, k_cache, v_cache, k_scale, v_scale, positions, slot_ids, inv_f,
                        self.expert_pool.hbm_pool, layer_slots_t[il], lay, cfg,
                    )
                    assert out_x is not None
                    x = out_x
                elif T == 1:
                    # Interleaved ring-buffered streaming layer: Attention overlaps DMA, await, prefetch next!
                    x_mid, h_ffn = gemma4_decode_attn_fast(
                        x, layer, k_cache, v_cache, k_scale, v_scale, positions, slot_ids, inv_f, cfg
                    )
                    if pending_pf is not None:
                        self.expert_pool.await_prefetch(pending_pf)
                        pending_pf = None
                    k_idx = stream_pos[il]
                    if k_idx + 1 < len(stream_layers):
                        # With R>=3 ring buffer, slot (k+1)%R was read R-1>=2 full DMA cycles ago
                        # (decode compute < DMA), so decode runs lock-free; R==2 syncs for safety.
                        if ring_size < 3 and k_idx >= 1:
                            sync_device(self.device)
                        nxt_il = stream_layers[k_idx + 1]
                        pending_pf = self.expert_pool.prefetch_direct_async(
                            stream_gids[nxt_il], stream_dst_slots[nxt_il]
                        )
                    out_x = gemma4_decode_ffn_fast(
                        x_mid, h_ffn, layer, self.expert_pool.hbm_pool, layer_slots_t[il], lay, cfg
                    )
                    assert out_x is not None
                    x = out_x
                else:
                    x_mid, h_ffn = gemma4_prefill_attn_cm_fast(
                        x, layer, k_cache, v_cache, k_scale, v_scale, positions, slot_ids, inv_f, cfg
                    )
                    if is_stream:
                        if pending_pf is not None:
                            self.expert_pool.await_prefetch(pending_pf)
                            pending_pf = None
                        k_idx = stream_pos[il]
                        if k_idx + 1 < len(stream_layers):
                            if k_idx >= max(1, ring_size - 1):
                                sync_device(self.device)
                            nxt_il = stream_layers[k_idx + 1]
                            pending_pf = self.expert_pool.prefetch_direct_async(
                                stream_gids[nxt_il], stream_dst_slots[nxt_il]
                            )
                    ffn_acc = eval_int4_g64_dense_slabs_fast(
                        self.expert_pool.hbm_pool, layer_slots_t[il], h_ffn, lay, activation="gelu_tanh", batch_size=cfg.ffn_slices
                    )
                    x = gemma4_ffn_post_fast(x_mid, ffn_acc, layer, eps=cfg.rms_norm_eps)
                    if (il + 1) % 8 == 0:
                        sync_device(self.device)
                record_layer(f"layer.{il:02d}", x)
        else:
            pending_pf = None
            recent_gids: List[List[int]] = []
            for il in range(cfg.num_hidden_layers):
                layer: Gemma4LayerTrunk = self.layers[il]
                hd = layer.head_dim
                n_kv = layer.n_kv
                n_rep = n_head // n_kv
                inv_f = self.inv_freq_swa if layer.is_swa else self.inv_freq_full

                # 1. Self-Attention
                residual = x
                if use_fast_slabs:
                    q, k, v = gemma4_attn_qkv_rope_fast(
                        x, layer, positions, inv_f, n_head=n_head, eps=cfg.rms_norm_eps
                    )
                else:
                    h = _rms_norm(x, layer.input_layernorm, cfg.rms_norm_eps)
                    q = layer.wq(h).reshape(T, n_head, hd)
                    k_raw = layer.wk(h).reshape(T, n_kv, hd)
                    v_raw = layer.wv(h).reshape(T, n_kv, hd) if layer.wv is not None else k_raw
                    q = _apply_rope_half(_rms_norm(q, layer.q_norm.reshape(1, 1, hd), cfg.rms_norm_eps), positions, inv_f)
                    k = _apply_rope_half(_rms_norm(k_raw, layer.k_norm.reshape(1, 1, hd), cfg.rms_norm_eps), positions, inv_f)
                    v = _rms_norm(v_raw, None, cfg.rms_norm_eps)  # weightless v_norm

                k_cache, v_cache = cache.kv_k[il], cache.kv_v[il]
                cap = k_cache.shape[0]
                slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
                if layer.is_swa:
                    slots = positions % cap
                    k_cache[slots] = k.to(k_cache.dtype)
                    v_cache[slots] = v.to(v_cache.dtype)
                else:
                    k_cache[positions] = k.to(k_cache.dtype)
                    v_cache[positions] = v.to(v_cache.dtype)

                # Gemma 4 uses unit attention scaling (1.0), NOT 1 / sqrt(hd)!
                if use_fast_slabs:
                    attn_out = sdpa_gqa_cached_fast(
                        q, k_cache, v_cache, positions, slot_ids, is_swa=layer.is_swa, scale=1.0
                    )
                    x, h_ffn = gemma4_attn_post_ffn_prep_fast(residual, attn_out, layer, eps=cfg.rms_norm_eps)
                    residual = x
                else:
                    if layer.is_swa:
                        dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
                        key_pos = positions.unsqueeze(1) - dist
                        mask = (key_pos >= 0) & (dist < cap)
                    else:
                        mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
                    q_g = q.reshape(T, n_kv, n_rep, hd)
                    scores = bf16_einsum_f32("tgrd,sgd->tgrs", q_g, k_cache).reshape(T, n_head, cap)
                    scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
                    probs = torch.softmax(scores, dim=-1)
                    attn_out = bf16_einsum_f32(
                        "tgrs,sgd->tgrd",
                        probs.reshape(T, n_kv, n_rep, cap),
                        v_cache,
                    ).reshape(T, n_head * hd)
                    attn_out = layer.wo(attn_out)
                    x = residual + _rms_norm(attn_out, layer.post_attention_layernorm, cfg.rms_norm_eps)
                    residual = x
                    h_ffn = _rms_norm(x, layer.pre_feedforward_layernorm, cfg.rms_norm_eps)

                # 2. Tiered Dense GeGLU FFN via TpuSyncExpertPool
                if pending_pf is not None:
                    self.expert_pool.await_prefetch(pending_pf)
                    pending_pf = None
                gids = [self.expert_pool.global_id(il, s) for s in range(cfg.ffn_slices)]
                hbm_slots = self.expert_pool.ensure_resident_batch(gids)
                if use_fast_slabs and il + 1 < cfg.num_hidden_layers:
                    next_gids = [self.expert_pool.global_id(il + 1, s) for s in range(cfg.ffn_slices)]
                    pin_all = list(gids)
                    for rg in recent_gids:
                        pin_all.extend(rg)
                    pending_pf = self.expert_pool.prefetch_async(next_gids, pinned_gids=pin_all)
                recent_gids.append(gids)
                if len(recent_gids) > 3:
                    recent_gids.pop(0)
                if use_fast_slabs:
                    ffn_acc = eval_int4_g64_dense_slabs_fast(
                        self.expert_pool.hbm_pool,
                        hbm_slots,
                        h_ffn,
                        lay,
                        activation="gelu_tanh",
                        batch_size=cfg.ffn_slices,
                    )
                    x = gemma4_ffn_post_fast(residual, ffn_acc, layer, eps=cfg.rms_norm_eps)
                else:
                    ffn_acc = torch.zeros((T, D), dtype=torch.float32, device=self.device)
                    for sid in hbm_slots:
                        blob = fetch_single_blob(self.expert_pool.hbm_pool, sid)
                        w_gu, w_dn, _ = dequant_pair_int4_g64_blobs(blob, lay)
                        gu = bf16_matmul_f32(h_ffn, w_gu.t())
                        act = F.gelu(gu[:, :slice_i], approximate="tanh") * gu[:, slice_i:]
                        ffn_acc = ffn_acc + bf16_matmul_f32(act, w_dn.t())
                        del blob, w_gu, w_dn, gu, act
                    if self.device.type == "tpu":
                        sync_device(self.device)
                    x = residual + _rms_norm(ffn_acc, layer.post_feedforward_layernorm, cfg.rms_norm_eps)
                    x = x * layer.layer_scalar
                record_layer(f"layer.{il:02d}", x)

        cache.seq_len += vlen
        x_sel = x[vlen - 1 : vlen] if return_last_only else x[:vlen]
        h_final = _rms_norm(x_sel, self.final_norm, cfg.rms_norm_eps)
        head = self.lm_head_separate if self.lm_head_separate is not None else self.embed_head
        logits = head.lm_head(h_final)
        if cfg.final_logit_softcapping > 0.0:
            cap = cfg.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)
        return logits

    @staticmethod
    def _make_i4_lin(p_np: np.ndarray, s_np: np.ndarray, dev: torch.device) -> Int4G64Lin:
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

    @staticmethod
    def _make_embed_head(p_np: np.ndarray, s_np: np.ndarray, dev: torch.device) -> TiedInt4G64EmbedHead:
        from siphon.kernels import is_fast_mode

        rows = int(p_np.shape[0])
        cols = int(p_np.shape[1] * 2)
        p_i32 = np.ascontiguousarray(p_np).view(np.int32).reshape(rows, cols // 8)
        if is_fast_mode() and dev.type == "tpu" and (rows % 128 == 0) and (cols % 128 == 0) and ((cols // 8) % 16 == 0):
            p_cm = np.ascontiguousarray(p_i32.T)  # [cols // 8, rows] int32
            ks = cols // 128
            ks_pad = ((ks + 7) // 8) * 8
            s_cm = np.zeros((ks_pad, rows), dtype=np.int32)
            s_cm[:ks, :] = np.ascontiguousarray(s_np).view(np.int32).reshape(rows, ks).T
            return TiedInt4G64EmbedHead(
                torch.empty((0, cols // 8), dtype=torch.int32, device=dev),
                torch.empty((0, cols // 64), dtype=torch.bfloat16, device=dev),
                rows,
                cols,
                p_cm=torch.from_numpy(p_cm).to(device=dev),
                s_cm=torch.from_numpy(s_cm).to(device=dev),
            )
        s_i16 = np.ascontiguousarray(s_np).view(np.int16).reshape(rows, cols // 64)
        return TiedInt4G64EmbedHead(
            torch.from_numpy(p_i32).to(device=dev),
            torch.from_numpy(s_i16).view(torch.bfloat16).to(device=dev),
            rows,
            cols,
        )

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        hbm_expert_gb: float = 6.0,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Gemma4Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        g_path = Path(gguf_path)
        reader = GgufModelReader(g_path, load_tokenizer_meta=False)
        cfg = Gemma4Config.from_gguf(reader)

        from siphon.kernels import is_fast_mode

        D = cfg.hidden_size
        slice_i = cfg.intermediate_size // cfg.ffn_slices
        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(2 * slice_i, D, D, slice_i)
        layout = pair_int4_g64_layout(2 * slice_i, D, D, slice_i, colmajor=use_cm)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_slabs = cfg.num_hidden_layers * cfg.ffn_slices
        hbm_slots = max(cfg.ffn_slices * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Gemma 4 31B from {g_path} on {dev} "
            f"(L={cfg.num_hidden_layers}, FFN slab={slot_bytes/1e6:.2f} MB, "
            f"HBM pool={min(hbm_slots, total_slabs)} / {total_slabs} slabs, MRU)",
            flush=True,
        )

        def load_i4(name: str) -> Int4G64Lin:
            p_np, s_np = reader.get_int4_g64(name)
            return cls._make_i4_lin(p_np, s_np, dev)

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        emb_p, emb_s = reader.get_int4_g64("token_embd.weight")
        embed_head = cls._make_embed_head(emb_p, emb_s, dev)
        lm_sep = None
        if not cfg.tie_word_embeddings and reader.has_tensor("output.weight"):
            op, os_ = reader.get_int4_g64("output.weight")
            lm_sep = cls._make_embed_head(op, os_, dev)
        final_norm = load_f32("output_norm.weight").reshape(-1)

        inv_freq_swa = torch.from_numpy(_make_inv_freq_swa(cfg.head_dim, cfg.rope_theta_swa)).to(dev)
        inv_freq_full = torch.from_numpy(
            _make_inv_freq_proportional(cfg.global_head_dim, cfg.rope_theta_full, cfg.partial_rotary_factor_full)
        ).to(dev)

        layers: List[Gemma4LayerTrunk] = []
        is_swa_flags = cfg.is_swa
        use_pallas_cm_attn = use_cm and (D % 128 == 0)
        for il in range(cfg.num_hidden_layers):
            b = f"blk.{il}."
            swa = is_swa_flags[il]
            hd = cfg.head_dim if swa else cfg.global_head_dim
            n_kv = cfg.num_key_value_heads if swa else cfg.num_global_key_value_heads
            has_wv = reader.has_tensor(f"{b}attn_v.weight")
            ls_name = f"{b}layer_output_scale.weight"
            layer_scalar = (
                load_f32(ls_name).reshape(1)
                if reader.has_tensor(ls_name)
                else torch.ones((1,), dtype=torch.float32, device=dev)
            )
            if use_pallas_cm_attn and ((cfg.num_attention_heads * hd) % 128 == 0):
                qp, qs = reader.get_int4_g64(f"{b}attn_q.weight")
                kp, ks = reader.get_int4_g64(f"{b}attn_k.weight")
                if has_wv:
                    vp, vs = reader.get_int4_g64(f"{b}attn_v.weight")
                    qkv_p = np.concatenate([qp, kp, vp], axis=0)
                    qkv_s = np.concatenate([qs, ks, vs], axis=0)
                    del vp, vs
                else:
                    qkv_p = np.concatenate([qp, kp], axis=0)
                    qkv_s = np.concatenate([qs, ks], axis=0)
                del qp, qs, kp, ks
                wqkv_p_np, wqkv_s_np, _ = pack_int4_g64_colmajor_matrix(
                    qkv_p, qkv_s, int(qkv_p.shape[0]), D, pad_out_mult=128
                )
                del qkv_p, qkv_s
                op, os_ = reader.get_int4_g64(f"{b}attn_output.weight")
                wo_p_np, wo_s_np, _ = pack_int4_g64_colmajor_matrix(
                    op, os_, D, cfg.num_attention_heads * hd, pad_out_mult=128
                )
                del op, os_
                layers.append(
                    Gemma4LayerTrunk(
                        is_swa=swa,
                        head_dim=hd,
                        n_kv=n_kv,
                        wq=None,
                        wk=None,
                        wv=None,
                        wo=None,
                        has_wv=has_wv,
                        wqkv_p_cm=torch.from_numpy(wqkv_p_np).to(device=dev, dtype=torch.int32),
                        wqkv_s_cm=torch.from_numpy(wqkv_s_np).to(device=dev, dtype=torch.int32),
                        wo_p_cm=torch.from_numpy(wo_p_np).to(device=dev, dtype=torch.int32),
                        wo_s_cm=torch.from_numpy(wo_s_np).to(device=dev, dtype=torch.int32),
                        q_norm=load_f32(f"{b}attn_q_norm.weight").reshape(-1),
                        k_norm=load_f32(f"{b}attn_k_norm.weight").reshape(-1),
                        input_layernorm=load_f32(f"{b}attn_norm.weight").reshape(-1),
                        post_attention_layernorm=load_f32(f"{b}post_attention_norm.weight").reshape(-1),
                        pre_feedforward_layernorm=load_f32(f"{b}ffn_norm.weight").reshape(-1),
                        post_feedforward_layernorm=load_f32(f"{b}post_ffw_norm.weight").reshape(-1),
                        layer_scalar=layer_scalar,
                    )
                )
                del wqkv_p_np, wqkv_s_np, wo_p_np, wo_s_np
            else:
                wv = load_i4(f"{b}attn_v.weight") if has_wv else None
                layers.append(
                    Gemma4LayerTrunk(
                        is_swa=swa,
                        head_dim=hd,
                        n_kv=n_kv,
                        wq=load_i4(f"{b}attn_q.weight"),
                        wk=load_i4(f"{b}attn_k.weight"),
                        wv=wv,
                        wo=load_i4(f"{b}attn_output.weight"),
                        q_norm=load_f32(f"{b}attn_q_norm.weight").reshape(-1),
                        k_norm=load_f32(f"{b}attn_k_norm.weight").reshape(-1),
                        input_layernorm=load_f32(f"{b}attn_norm.weight").reshape(-1),
                        post_attention_layernorm=load_f32(f"{b}post_attention_norm.weight").reshape(-1),
                        pre_feedforward_layernorm=load_f32(f"{b}ffn_norm.weight").reshape(-1),
                        post_feedforward_layernorm=load_f32(f"{b}post_ffw_norm.weight").reshape(-1),
                        layer_scalar=layer_scalar,
                    )
                )
            if (il + 1) % 15 == 0 or il == cfg.num_hidden_layers - 1:
                print(f"[siphon/torch]   loaded Gemma 4 INT4-g64 attention layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        pool = TpuSyncExpertPool(
            num_layers=cfg.num_hidden_layers,
            num_experts_per_layer=cfg.ffn_slices,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"gemma4_{'cm_' if use_cm else ''}{g_path.stem[:20]}",
            eviction_policy="mru",
            device=dev,
        )

        if not pool.warm_booted:
            for il in range(cfg.num_hidden_layers):
                b = f"blk.{il}."
                gate_p, gate_s = reader.get_int4_g64(f"{b}ffn_gate.weight")  # [inter, D//2], [inter, D//64]
                up_p, up_s = reader.get_int4_g64(f"{b}ffn_up.weight")
                dn_p, dn_s = reader.get_int4_g64(f"{b}ffn_down.weight")      # [D, inter//2], [D, inter//64]
                blobs = []
                for s in range(cfg.ffn_slices):
                    r0, r1 = s * slice_i, (s + 1) * slice_i
                    c0_p, c1_p = r0 // 2, r1 // 2
                    c0_s, c1_s = r0 // 64, r1 // 64
                    blobs.append(
                        _pack_ffn_slice_int4_g64(
                            gate_p[r0:r1],
                            gate_s[r0:r1],
                            up_p[r0:r1],
                            up_s[r0:r1],
                            dn_p[:, c0_p:c1_p],
                            dn_s[:, c0_s:c1_s],
                            layout,
                        )
                    )
                pool.populate_batch(
                    [pool.global_id(il, s) for s in range(cfg.ffn_slices)],
                    np.stack(blobs, axis=0),
                )
                if (il + 1) % 15 == 0 or il == cfg.num_hidden_layers - 1:
                    print(f"[siphon/torch]   packed Gemma 4 FFN slabs layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        reader.close()
        slab_sched = (
            build_interleaved_slab_schedule(cfg.num_hidden_layers, cfg.ffn_slices, pool.hbm_slots, dev)
            if use_pallas_cm_attn
            else None
        )
        pool.finalize_loading(
            warm_priority_ids=slab_sched["warm_priority_ids"] if slab_sched is not None else None
        )
        sync_device(dev)
        sched_msg = (
            f"all {total_slabs} slabs pinned"
            if (slab_sched and slab_sched["all_pinned"])
            else (
                f"{slab_sched['total_stream_slabs']} streamed slabs (buf_k={slab_sched['buf_k']}, R={slab_sched['ring_size']}) "
                f"across {len(slab_sched['stream_layers'])} layers"
                if slab_sched
                else "MRU"
            )
        )
        print(
            f"[siphon/torch] Gemma 4 31B ready in {time.perf_counter()-t0:.1f}s "
            f"(backend={pool.backend_name}, schedule={sched_msg})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_head=embed_head,
            lm_head_separate=lm_sep,
            final_norm=final_norm,
            inv_freq_swa=inv_freq_swa,
            inv_freq_full=inv_freq_full,
            layers=layers,
            expert_pool=pool,
            slice_layout=layout,
            slab_schedule=slab_sched,
            device=dev,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        hbm_expert_gb: float = 6.0,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Gemma4Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        m_dir = Path(model_dir)
        with open(m_dir / "config.json", "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        cfg = Gemma4Config.from_dict(raw_cfg)
        st = SafetensorsModelReader(m_dir)
        try:
            prefix = "model.language_model." if st.has_tensor("model.language_model.embed_tokens.weight") else "model."
            from siphon.kernels import is_fast_mode

            D = cfg.hidden_size
            slice_i = cfg.intermediate_size // cfg.ffn_slices
            use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(2 * slice_i, D, D, slice_i)
            layout = pair_int4_g64_layout(2 * slice_i, D, D, slice_i, colmajor=use_cm)
            slot_rows, slot_cols = layout["slot_shape"]
            slot_bytes = slot_rows * slot_cols * 4
            total_slabs = cfg.num_hidden_layers * cfg.ffn_slices
            hbm_slots = max(cfg.ffn_slices * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

            print(
                f"[siphon/torch] Loading Gemma 4 31B safetensors from {m_dir} on {dev} "
                f"(L={cfg.num_hidden_layers}, FFN slab={slot_bytes/1e6:.2f} MB, "
                f"HBM pool={min(hbm_slots, total_slabs)} / {total_slabs} slabs, MRU)",
                flush=True,
            )

            def load_i4(name: str) -> Int4G64Lin:
                w = st.get_f32(name)
                p_np, s_np = quantize_int4_g64_np(w)
                return cls._make_i4_lin(p_np, s_np, dev)

            def load_f32(name: str) -> torch.Tensor:
                return torch.from_numpy(st.get_f32(name)).to(device=dev, dtype=torch.float32)

            emb_w = st.get_f32(f"{prefix}embed_tokens.weight")
            emb_p, emb_s = quantize_int4_g64_np(emb_w)
            embed_head = cls._make_embed_head(emb_p, emb_s, dev)
            del emb_w

            lm_sep = None
            if not cfg.tie_word_embeddings and st.has_tensor("lm_head.weight"):
                op, os_ = quantize_int4_g64_np(st.get_f32("lm_head.weight"))
                lm_sep = cls._make_embed_head(op, os_, dev)
            final_norm = load_f32(f"{prefix}norm.weight").reshape(-1)

            inv_freq_swa = torch.from_numpy(_make_inv_freq_swa(cfg.head_dim, cfg.rope_theta_swa)).to(dev)
            inv_freq_full = torch.from_numpy(
                _make_inv_freq_proportional(cfg.global_head_dim, cfg.rope_theta_full, cfg.partial_rotary_factor_full)
            ).to(dev)

            layers: List[Gemma4LayerTrunk] = []
            is_swa_flags = cfg.is_swa
            use_pallas_cm_attn = use_cm and (D % 128 == 0)
            for il in range(cfg.num_hidden_layers):
                lp = f"{prefix}layers.{il}."
                swa = is_swa_flags[il]
                hd = cfg.head_dim if swa else cfg.global_head_dim
                n_kv = cfg.num_key_value_heads if swa else cfg.num_global_key_value_heads
                v_name = f"{lp}self_attn.v_proj.weight"
                has_wv = st.has_tensor(v_name)
                ls_name = f"{lp}layer_scalar"
                layer_scalar = (
                    load_f32(ls_name).reshape(1)
                    if st.has_tensor(ls_name)
                    else torch.ones((1,), dtype=torch.float32, device=dev)
                )
                if use_pallas_cm_attn and ((cfg.num_attention_heads * hd) % 128 == 0):
                    qp, qs = quantize_int4_g64_np(st.get_f32(f"{lp}self_attn.q_proj.weight"))
                    kp, ks = quantize_int4_g64_np(st.get_f32(f"{lp}self_attn.k_proj.weight"))
                    if has_wv:
                        vp, vs = quantize_int4_g64_np(st.get_f32(v_name))
                        qkv_p = np.concatenate([qp, kp, vp], axis=0)
                        qkv_s = np.concatenate([qs, ks, vs], axis=0)
                        del vp, vs
                    else:
                        qkv_p = np.concatenate([qp, kp], axis=0)
                        qkv_s = np.concatenate([qs, ks], axis=0)
                    del qp, qs, kp, ks
                    wqkv_p_np, wqkv_s_np, _ = pack_int4_g64_colmajor_matrix(
                        qkv_p, qkv_s, int(qkv_p.shape[0]), D, pad_out_mult=128
                    )
                    del qkv_p, qkv_s
                    op, os_ = quantize_int4_g64_np(st.get_f32(f"{lp}self_attn.o_proj.weight"))
                    wo_p_np, wo_s_np, _ = pack_int4_g64_colmajor_matrix(
                        op, os_, D, cfg.num_attention_heads * hd, pad_out_mult=128
                    )
                    del op, os_
                    layers.append(
                        Gemma4LayerTrunk(
                            is_swa=swa,
                            head_dim=hd,
                            n_kv=n_kv,
                            wq=None,
                            wk=None,
                            wv=None,
                            wo=None,
                            has_wv=has_wv,
                            wqkv_p_cm=torch.from_numpy(wqkv_p_np).to(device=dev, dtype=torch.int32),
                            wqkv_s_cm=torch.from_numpy(wqkv_s_np).to(device=dev, dtype=torch.int32),
                            wo_p_cm=torch.from_numpy(wo_p_np).to(device=dev, dtype=torch.int32),
                            wo_s_cm=torch.from_numpy(wo_s_np).to(device=dev, dtype=torch.int32),
                            q_norm=load_f32(f"{lp}self_attn.q_norm.weight").reshape(-1),
                            k_norm=load_f32(f"{lp}self_attn.k_norm.weight").reshape(-1),
                            input_layernorm=load_f32(f"{lp}input_layernorm.weight").reshape(-1),
                            post_attention_layernorm=load_f32(f"{lp}post_attention_layernorm.weight").reshape(-1),
                            pre_feedforward_layernorm=load_f32(f"{lp}pre_feedforward_layernorm.weight").reshape(-1),
                            post_feedforward_layernorm=load_f32(f"{lp}post_feedforward_layernorm.weight").reshape(-1),
                            layer_scalar=layer_scalar,
                        )
                    )
                    del wqkv_p_np, wqkv_s_np, wo_p_np, wo_s_np
                else:
                    wv = load_i4(v_name) if has_wv else None
                    layers.append(
                        Gemma4LayerTrunk(
                            is_swa=swa,
                            head_dim=hd,
                            n_kv=n_kv,
                            wq=load_i4(f"{lp}self_attn.q_proj.weight"),
                            wk=load_i4(f"{lp}self_attn.k_proj.weight"),
                            wv=wv,
                            wo=load_i4(f"{lp}self_attn.o_proj.weight"),
                            q_norm=load_f32(f"{lp}self_attn.q_norm.weight").reshape(-1),
                            k_norm=load_f32(f"{lp}self_attn.k_norm.weight").reshape(-1),
                            input_layernorm=load_f32(f"{lp}input_layernorm.weight").reshape(-1),
                            post_attention_layernorm=load_f32(f"{lp}post_attention_layernorm.weight").reshape(-1),
                            pre_feedforward_layernorm=load_f32(f"{lp}pre_feedforward_layernorm.weight").reshape(-1),
                            post_feedforward_layernorm=load_f32(f"{lp}post_feedforward_layernorm.weight").reshape(-1),
                            layer_scalar=layer_scalar,
                        )
                    )
                if (il + 1) % 15 == 0 or il == cfg.num_hidden_layers - 1:
                    print(f"[siphon/torch]   loaded Gemma 4 INT4-g64 attention layer {il+1}/{cfg.num_hidden_layers}", flush=True)

            pool = TpuSyncExpertPool(
                num_layers=cfg.num_hidden_layers,
                num_experts_per_layer=cfg.ffn_slices,
                slot_shape=(slot_rows, slot_cols),
                hbm_slots=hbm_slots,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                model_uid=f"gemma4_{'cm_' if use_cm else ''}{m_dir.name[:20]}",
                eviction_policy="mru",
                device=dev,
            )

            if not pool.warm_booted:
                for il in range(cfg.num_hidden_layers):
                    lp = f"{prefix}layers.{il}.mlp."
                    gate_p, gate_s = quantize_int4_g64_np(st.get_f32(f"{lp}gate_proj.weight"))
                    up_p, up_s = quantize_int4_g64_np(st.get_f32(f"{lp}up_proj.weight"))
                    dn_p, dn_s = quantize_int4_g64_np(st.get_f32(f"{lp}down_proj.weight"))
                    blobs = []
                    for s in range(cfg.ffn_slices):
                        r0, r1 = s * slice_i, (s + 1) * slice_i
                        c0_p, c1_p = r0 // 2, r1 // 2
                        c0_s, c1_s = r0 // 64, r1 // 64
                        blobs.append(
                            _pack_ffn_slice_int4_g64(
                                gate_p[r0:r1],
                                gate_s[r0:r1],
                                up_p[r0:r1],
                                up_s[r0:r1],
                                dn_p[:, c0_p:c1_p],
                                dn_s[:, c0_s:c1_s],
                                layout,
                            )
                        )
                    pool.populate_batch(
                        [pool.global_id(il, s) for s in range(cfg.ffn_slices)],
                        np.stack(blobs, axis=0),
                    )
                    if (il + 1) % 15 == 0 or il == cfg.num_hidden_layers - 1:
                        print(f"[siphon/torch]   packed Gemma 4 FFN slabs layer {il+1}/{cfg.num_hidden_layers}", flush=True)
        finally:
            st.close()

        slab_sched = (
            build_interleaved_slab_schedule(cfg.num_hidden_layers, cfg.ffn_slices, pool.hbm_slots, dev)
            if use_pallas_cm_attn
            else None
        )
        pool.finalize_loading(
            warm_priority_ids=slab_sched["warm_priority_ids"] if slab_sched is not None else None
        )
        sync_device(dev)
        sched_msg = (
            f"all {total_slabs} slabs pinned"
            if (slab_sched and slab_sched["all_pinned"])
            else (
                f"{slab_sched['total_stream_slabs']} streamed slabs (buf_k={slab_sched['buf_k']}, R={slab_sched['ring_size']}) "
                f"across {len(slab_sched['stream_layers'])} layers"
                if slab_sched
                else "MRU"
            )
        )
        print(
            f"[siphon/torch] Gemma 4 31B ready in {time.perf_counter()-t0:.1f}s "
            f"(backend={pool.backend_name}, schedule={sched_msg})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_head=embed_head,
            lm_head_separate=lm_sep,
            final_norm=final_norm,
            inv_freq_swa=inv_freq_swa,
            inv_freq_full=inv_freq_full,
            layers=layers,
            expert_pool=pool,
            slice_layout=layout,
            slab_schedule=slab_sched,
            device=dev,
        )
