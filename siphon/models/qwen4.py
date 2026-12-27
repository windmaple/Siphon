"""Qwen4-35B-A3B & Qwen3.8-Flash-Next (qwen4_moe / qwen4_exp) in PyTorch + TorchTPU + tpu-sync.

Implements the exact Qwen4 / Qwen3.8-Flash-Next architecture on TorchTPU (`device="tpu"`):
  - Hybrid Gated DeltaNet (linear_attention) + QSA Full Attention (every 4th layer)
  - Hyper-Connections (hc=4) around every attention/GDN and MoE sublayer + final mixer
    (all HC norms, Q/K norms, indexer Q/K norms, and PLE norms use `(1 + w)` scaling!)
  - Per-Layer Embeddings (PLE) at layer 1 (`ple_layer_ids=[2]`):
    16-head bigram/trigram hashed lookup streamed directly from SSD (`~/data`),
    key/value projection, signed-sqrt sigmoid gate, and dilated causal conv1d (K=4, dil=3)
  - Gated DeltaNet (GDN): conv1d(K=4) + SiLU + L2-norm Q/K + grouped head pairing,
    exact delta-rule state recurrence with `1/sqrt(128)` output scaling and gated RMSNorm
  - QSA Full Attention: query | sigmoid gate, partial NeoX RoPE (64 dims, theta=1e7),
    block-4 sparse indexer (budget=2048)
  - 256 (Qwen4) or 512 (Qwen3.8) INT4-g64 routed experts + sigmoid-gated shared expert,
    streamed across TPU HBM <-> tpu-sync Host DRAM <-> SSD via TpuSyncExpertPool!
"""

from __future__ import annotations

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

from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    can_use_colmajor_pair,
    eval_int4_g64_moe_chunk,
    int8_linear,
    pack_qwen4_layer_int4_g64_batch,
    quantize_int8_rowwise_np,
    qwen4_expert_layout,
)
from siphon.safetensors_io import SafetensorsModelReader, bf16_u16_to_f32
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


@dataclass
class Qwen4Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    vocab_size: int = 248320
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    hc_count: int = 4
    hc_lowrank: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    indexer_n_heads: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    ple_conv_kernel_size: int = 4
    ple_embed_dim: int = 2048
    ple_layer_ids: Tuple[int, ...] = (2,)
    split_ngram_parts: int = 128
    rms_norm_eps: float = 1e-6
    eos_token_id: int = 248044
    norm_topk_prob: bool = True
    gdn_modulo_heads: bool = False
    layer_types: Tuple[str, ...] = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
    )

    @property
    def n_rot(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def is_full(self) -> Tuple[bool, ...]:
        return tuple(lt == "full_attention" for lt in self.layer_types)

    def has_ple(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.ple_layer_ids

    @classmethod
    def from_hf_config(cls, cfg: dict) -> "Qwen4Config":
        tc = cfg.get("text_config", cfg)
        rp = tc.get("rope_parameters", {})
        n_layers = tc.get("num_hidden_layers", 40)
        ltypes = tc.get("layer_types")
        if not ltypes:
            iv = tc.get("full_attention_interval", 4)
            ltypes = [
                "full_attention" if (i + 1) % iv == 0 else "linear_attention"
                for i in range(n_layers)
            ]
        return cls(
            hidden_size=tc.get("hidden_size", 2048),
            num_hidden_layers=n_layers,
            vocab_size=tc.get("vocab_size", 248320),
            num_attention_heads=tc.get("num_attention_heads", 16),
            num_key_value_heads=tc.get("num_key_value_heads", 2),
            head_dim=tc.get("head_dim", 256),
            partial_rotary_factor=rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
            rope_theta=rp.get("rope_theta", tc.get("rope_theta", 10000000.0)),
            linear_conv_kernel_dim=tc.get("linear_conv_kernel_dim", 4),
            linear_key_head_dim=tc.get("linear_key_head_dim", 128),
            linear_num_key_heads=tc.get("linear_num_key_heads", 16),
            linear_num_value_heads=tc.get("linear_num_value_heads", 32),
            linear_value_head_dim=tc.get("linear_value_head_dim", 128),
            hc_count=tc.get("hc_count", 4),
            hc_lowrank=tc.get("hc_lowrank", 256),
            indexer_budget=tc.get("indexer_budget", 2048),
            indexer_compress_ratio=tc.get("indexer_compress_ratio", 4),
            indexer_head_dim=tc.get("indexer_head_dim", 128),
            indexer_kv_heads=tc.get("indexer_kv_heads", 1),
            indexer_n_heads=tc.get("indexer_n_heads", 4),
            num_experts=tc.get("num_experts", 256),
            num_experts_per_tok=tc.get("num_experts_per_tok", 8),
            moe_intermediate_size=tc.get("moe_intermediate_size", 512),
            shared_expert_intermediate_size=tc.get("shared_expert_intermediate_size", 512),
            ngram_size=tc.get("ngram_size", 3),
            heads_per_ngram=tc.get("heads_per_ngram", 8),
            ngram_vocab_size_base=tc.get("ngram_vocab_size_base", 10000000),
            ple_conv_kernel_size=tc.get("ple_conv_kernel_size", 4),
            ple_embed_dim=tc.get("ple_embed_dim", 2048),
            ple_layer_ids=tuple(tc.get("ple_layer_ids", [2])),
            split_ngram_parts=tc.get("split_ngram_parts", 128),
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            eos_token_id=tc.get("eos_token_id", cfg.get("eos_token_id", 248044)),
            norm_topk_prob=tc.get("norm_topk_prob", True),
            layer_types=tuple(ltypes),
        )


# ---------------------------------------------------------------------------
# SSD-streamed Per-Layer Embedding (PLE) N-gram Table Reader
# ---------------------------------------------------------------------------

    @classmethod
    def from_gguf_meta(cls, reader) -> "Qwen4Config":
        arch = reader.arch
        p = f"{arch}."
        n_layers = reader.meta_int(f"{p}block_count", 48)
        iv = reader.meta_int(f"{p}full_attention_interval", 4)
        hd = reader.meta_int(f"{p}attention.key_length", 256)
        n_rot = reader.meta_int(f"{p}rope.dimension_count", 64)
        D = reader.meta_int(f"{p}embedding_length", 2560)
        hk = reader.meta_int(f"{p}ssm.group_count", 16)
        hv = reader.meta_int(f"{p}ssm.time_step_rank", 48)
        hs = reader.meta_int(f"{p}ssm.state_size", 128)
        ff = reader.meta_int(f"{p}expert_feed_forward_length", 640)
        ple_mult = reader.meta.get(f"{p}ple.layer_multipliers", None)
        ple_off = reader.meta.get(f"{p}ple.head_offsets", None)
        ngram_size = int(len(ple_mult)) if ple_mult is not None and len(ple_mult) > 0 else 3
        n_ple_heads = int(len(ple_off)) if ple_off is not None and len(ple_off) > 0 else 16
        heads_per = max(1, n_ple_heads // max(1, ngram_size - 1))
        ple_t = reader.tensors.get("per_layer_token_embd.weight")
        ple_dim = int(ple_t.dims[0]) * n_ple_heads if ple_t is not None else D
        ple_lids = tuple(
            il + 1 for il in range(n_layers) if reader.has_tensor(f"blk.{il}.ple_key.weight")
        )
        tok_t = reader.tensors["token_embd.weight"]
        return cls(
            hidden_size=D,
            num_hidden_layers=n_layers,
            vocab_size=int(tok_t.dims[1]),
            num_attention_heads=reader.meta_int(f"{p}attention.head_count", 24),
            num_key_value_heads=reader.meta_int(f"{p}attention.head_count_kv", 2),
            head_dim=hd,
            partial_rotary_factor=float(n_rot) / float(hd),
            rope_theta=reader.meta_float(f"{p}rope.freq_base", 10000000.0),
            linear_conv_kernel_dim=reader.meta_int(f"{p}ssm.conv_kernel", 4),
            linear_key_head_dim=hs,
            linear_num_key_heads=hk,
            linear_num_value_heads=hv,
            linear_value_head_dim=hs,
            hc_count=reader.meta_int(f"{p}hyper_connection.count", 4),
            hc_lowrank=reader.meta_int(f"{p}hyper_connection.low_rank", 320),
            indexer_budget=reader.meta_int(f"{p}attention.indexer.top_k", 2048),
            indexer_compress_ratio=4,
            indexer_head_dim=reader.meta_int(f"{p}attention.indexer.key_length", 128),
            indexer_kv_heads=1,
            indexer_n_heads=reader.meta_int(f"{p}attention.indexer.head_count", 4),
            num_experts=reader.meta_int(f"{p}expert_count", 512),
            num_experts_per_tok=reader.meta_int(f"{p}expert_used_count", 10),
            moe_intermediate_size=ff,
            shared_expert_intermediate_size=ff,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
            ple_conv_kernel_size=4,
            ple_embed_dim=ple_dim,
            ple_layer_ids=ple_lids if ple_lids else (2,),
            rms_norm_eps=reader.meta_float(f"{p}attention.layer_norm_rms_epsilon", 1e-6),
            eos_token_id=reader.meta_int(f"{p}ple.eos_token_id", 248044),
            norm_topk_prob=True,
            gdn_modulo_heads=True,
            layer_types=tuple(
                "full_attention" if (i + 1) % iv == 0 else "linear_attention" for i in range(n_layers)
            ),
        )


class GgufPleTable:
    """SSD-streamed GGUF per_layer_token_embd.weight reader for Qwen3.8-Flash-Next."""

    def __init__(self, reader, cfg: Qwen4Config):
        self.reader = reader
        self.cfg = cfg
        p = f"{reader.arch}."
        self.mult = np.asarray(reader.meta[f"{p}ple.layer_multipliers"], dtype=np.uint64).reshape(-1)
        self.offsets = np.asarray(reader.meta[f"{p}ple.head_offsets"], dtype=np.uint64).reshape(-1)
        self.vocab_sizes = np.asarray(reader.meta[f"{p}ple.head_vocab_sizes"], dtype=np.uint64).reshape(-1)
        self.ngram = int(len(self.mult))
        self.n_heads = int(len(self.offsets))
        self.heads_per = max(1, self.n_heads // max(1, self.ngram - 1))
        self.eos_id = cfg.eos_token_id
        t = reader.tensors["per_layer_token_embd.weight"]
        self.head_dim = int(t.dims[0])
        self.total_rows = int(t.dims[1])

    def close(self) -> None:
        self.reader.close()

    def hash_rows(self, token_ids: Sequence[int], ctx: Tuple[int, int]) -> np.ndarray:
        n = len(token_ids)
        c = self.ngram - 1
        hist = list(ctx) + [int(t) for t in token_ids]
        out = np.empty((n, self.n_heads), dtype=np.uint64)
        eos = self.eos_id
        for i in range(n):
            p = c + i
            sh = [eos] * self.ngram
            for s in range(self.ngram):
                ok = (p - s) >= 0
                if ok:
                    for q in range(p - s, p):
                        if hist[q] == eos:
                            ok = False
                            break
                sh[s] = hist[p - s] if ok else eos
            for g in range(2, self.ngram + 1):
                mixed = np.uint64(sh[0]) * self.mult[0]
                for pos in range(1, g):
                    mixed ^= np.uint64(sh[pos]) * self.mult[pos]
                for hh in range(self.heads_per):
                    h = (g - 2) * self.heads_per + hh
                    out[i, h] = (mixed % self.vocab_sizes[h]) + self.offsets[h]
        return out

    def gather(self, token_ids: Sequence[int], ctx: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        n = len(token_ids)
        rows = self.hash_rows(token_ids, ctx)
        out = np.zeros((n, self.n_heads, self.head_dim), dtype=np.float32)
        for t_i in range(n):
            for h in range(self.n_heads):
                r = int(rows[t_i, h])
                if r < self.total_rows:
                    out[t_i, h] = self.reader.read_row_f32("per_layer_token_embd.weight", r)
        hist = list(ctx) + [int(t) for t in token_ids]
        return out.reshape(n, self.cfg.ple_embed_dim), (hist[-2], hist[-1])


class SsdPleTable:
    """Reads Qwen4's 10M+ row PLE n-gram table directly from SSD safetensors shards via os.pread."""

    def __init__(self, reader: SafetensorsModelReader, layer_idx: int, cfg: Qwen4Config):
        self.cfg = cfg
        self.ngram = cfg.ngram_size
        self.heads_per = cfg.heads_per_ngram
        self.n_heads = (self.ngram - 1) * self.heads_per
        self.head_dim = cfg.ple_embed_dim // self.n_heads
        self.eos_id = cfg.eos_token_id

        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding"
        self.mult = np.asarray(reader.get_raw_u8_or_np(f"{prefix}.layer_multipliers"), dtype=np.uint64).reshape(-1)
        self.offsets = np.asarray(reader.get_raw_u8_or_np(f"{prefix}.ngram_heads_offsets"), dtype=np.uint64).reshape(-1)
        self.vocab_sizes = np.asarray(reader.get_raw_u8_or_np(f"{prefix}.ngram_heads_vocab_sizes"), dtype=np.uint64).reshape(-1)

        self._fds: Dict[str, int] = {}
        self._shards: List[Tuple[int, int, int, int, str]] = []
        cur_row = 0
        for s_idx in range(cfg.split_ngram_parts):
            tname = f"{prefix}.ngram_embedding.shard_{s_idx}.weight"
            if not reader.has_tensor(tname):
                break
            path, dtype_str, shape, abs_off, _ = reader.get_tensor_header_info(tname)
            p_str = str(path)
            if p_str not in self._fds:
                self._fds[p_str] = os.open(p_str, os.O_RDONLY)
            n_rows = int(shape[0])
            self._shards.append((self._fds[p_str], abs_off, cur_row, cur_row + n_rows, dtype_str))
            cur_row += n_rows
        self._shard_starts = np.array([s[2] for s in self._shards], dtype=np.int64)
        self.total_rows = cur_row

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def hash_rows(self, token_ids: Sequence[int], ctx: Tuple[int, int]) -> np.ndarray:
        n = len(token_ids)
        c = self.ngram - 1
        hist = list(ctx) + [int(t) for t in token_ids]
        out = np.empty((n, self.n_heads), dtype=np.uint64)
        eos = self.eos_id
        for i in range(n):
            p = c + i
            sh = [eos] * self.ngram
            for s in range(self.ngram):
                ok = (p - s) >= 0
                if ok:
                    for q in range(p - s, p):
                        if hist[q] == eos:
                            ok = False
                            break
                sh[s] = hist[p - s] if ok else eos
            for g in range(2, self.ngram + 1):
                mixed = np.uint64(sh[0]) * self.mult[0]
                for pos in range(1, g):
                    mixed ^= np.uint64(sh[pos]) * self.mult[pos]
                for hh in range(self.heads_per):
                    h = (g - 2) * self.heads_per + hh
                    out[i, h] = (mixed % self.vocab_sizes[h]) + self.offsets[h]
        return out

    def gather(self, token_ids: Sequence[int], ctx: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        n = len(token_ids)
        rows = self.hash_rows(token_ids, ctx)
        out = np.zeros((n, self.n_heads, self.head_dim), dtype=np.float32)

        for t in range(n):
            for h in range(self.n_heads):
                r = int(rows[t, h])
                if r >= self.total_rows:
                    continue
                s_idx = int(np.searchsorted(self._shard_starts, r, side="right")) - 1
                fd, base_off, start_row, _, dtype_str = self._shards[s_idx]
                local_r = r - start_row
                if dtype_str == "BF16":
                    rb = self.head_dim * 2
                    raw = os.pread(fd, rb, base_off + local_r * rb)
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    out[t, h] = bf16_u16_to_f32(u16)
                elif dtype_str == "F32":
                    rb = self.head_dim * 4
                    raw = os.pread(fd, rb, base_off + local_r * rb)
                    out[t, h] = np.frombuffer(raw, dtype=np.float32)
                elif dtype_str == "F16":
                    rb = self.head_dim * 2
                    raw = os.pread(fd, rb, base_off + local_r * rb)
                    out[t, h] = np.frombuffer(raw, dtype=np.float16).astype(np.float32)

        hist = list(ctx) + [int(t) for t in token_ids]
        return out.reshape(n, self.cfg.ple_embed_dim), (hist[-2], hist[-1])


class DummyPleTable:
    def __init__(self, cfg: Qwen4Config):
        self.cfg = cfg

    def gather(self, token_ids: Sequence[int], ctx: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        n = len(token_ids)
        hist = list(ctx) + [int(t) for t in token_ids]
        return np.zeros((n, self.cfg.ple_embed_dim), dtype=np.float32), (hist[-2], hist[-1])

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Pure PyTorch / TorchTPU math primitives
# ---------------------------------------------------------------------------

def _rms_norm_1pw(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf * inv * (1.0 + w.to(torch.float32))


def _rms_norm_plain(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf * inv * w.to(torch.float32)


def _apply_partial_rope(
    x: torch.Tensor, positions: torch.Tensor, n_rot: int, rope_theta: float
) -> torch.Tensor:
    half = n_rot // 2
    idx = torch.arange(0, n_rot, 2, dtype=torch.float32, device=x.device)
    freqs = 1.0 / (rope_theta ** (idx / float(n_rot)))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)  # [T, half]
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    x_rot = x[..., :n_rot]
    x_pass = x[..., n_rot:]
    a = x_rot[..., :half]
    b = x_rot[..., half:]
    rot_out = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return torch.cat([rot_out, x_pass], dim=-1)


class Int8LinearWeights(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class HcBlockWeights(nn.Module):
    def __init__(
        self,
        hc_norm: torch.Tensor,
        down: Int8LinearWeights,
        up: Int8LinearWeights,
        inject: Optional[Int8LinearWeights] = None,
    ):
        super().__init__()
        self.register_buffer("hc_norm", hc_norm, persistent=False)
        self.down = down
        self.up = up
        self.inject = inject

    def read(self, h: torch.Tensor, hc: int, D: int, eps: float) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T = h.shape[0]
        w_norm = self.hc_norm.reshape(1, hc, D)
        hn = _rms_norm_1pw(h, w_norm, eps)
        hn_flat = hn.reshape(T, hc * D)
        t = F.silu(self.down(hn_flat) / float(hc))
        u = self.up(t).reshape(T, hc, D)
        x = torch.sum(torch.sigmoid(u) * hn, dim=1) / float(hc)
        raw = self.inject(hn_flat) if self.inject is not None else None
        return x, raw


def _hc_inject(h: torch.Tensor, y: torch.Tensor, raw: torch.Tensor, hc: int) -> torch.Tensor:
    wgt = 2.0 * torch.sigmoid(raw / float(hc))
    return h + y.unsqueeze(1) * wgt.unsqueeze(-1)


class Qwen4PleWeights(nn.Module):
    def __init__(
        self,
        key_proj: Int8LinearWeights,
        value_proj: Int8LinearWeights,
        conv1d: torch.Tensor,
        norm_key: torch.Tensor,
        norm_query: torch.Tensor,
        norm_conv: torch.Tensor,
    ):
        super().__init__()
        self.key_proj = key_proj
        self.value_proj = value_proj
        self.register_buffer("conv1d", conv1d, persistent=False)
        self.register_buffer("norm_key", norm_key, persistent=False)
        self.register_buffer("norm_query", norm_query, persistent=False)
        self.register_buffer("norm_conv", norm_conv, persistent=False)


class Qwen4LayerTrunk(nn.Module):
    def __init__(
        self,
        is_full: bool,
        hc_attn: HcBlockWeights,
        hc_mlp: HcBlockWeights,
        mixer_params: Dict[str, object],
        router_w: torch.Tensor,
        sh_gate: Int8LinearWeights,
        sh_up: Int8LinearWeights,
        sh_down: Int8LinearWeights,
        sh_gate_w: torch.Tensor,
        ple: Optional[Qwen4PleWeights] = None,
    ):
        super().__init__()
        self.is_full = is_full
        self.hc_attn = hc_attn
        self.hc_mlp = hc_mlp
        self.ple = ple

        if is_full:
            self.q_proj: Int8LinearWeights = mixer_params["q_proj"]
            self.k_proj: Int8LinearWeights = mixer_params["k_proj"]
            self.v_proj: Int8LinearWeights = mixer_params["v_proj"]
            self.o_proj: Int8LinearWeights = mixer_params["o_proj"]
            self.register_buffer("q_norm", mixer_params["q_norm"], persistent=False)
            self.register_buffer("k_norm", mixer_params["k_norm"], persistent=False)
            self.ix_qk_proj: Int8LinearWeights = mixer_params["ix_qk_proj"]
            self.register_buffer("ix_q_ln", mixer_params["ix_q_ln"], persistent=False)
            self.register_buffer("ix_k_ln", mixer_params["ix_k_ln"], persistent=False)
        else:
            self.in_proj_qkv: Int8LinearWeights = mixer_params["in_proj_qkv"]
            self.in_proj_z: Int8LinearWeights = mixer_params["in_proj_z"]
            self.out_proj: Int8LinearWeights = mixer_params["out_proj"]
            self.register_buffer("in_proj_a", mixer_params["in_proj_a"], persistent=False)
            self.register_buffer("in_proj_b", mixer_params["in_proj_b"], persistent=False)
            self.register_buffer("conv1d", mixer_params["conv1d"], persistent=False)
            self.register_buffer("A_log", mixer_params["A_log"], persistent=False)
            self.register_buffer("dt_bias", mixer_params["dt_bias"], persistent=False)
            self.register_buffer("gdn_norm", mixer_params["gdn_norm"], persistent=False)

        self.register_buffer("router_w", router_w, persistent=False)
        self.sh_gate = sh_gate
        self.sh_up = sh_up
        self.sh_down = sh_down
        self.register_buffer("sh_gate_w", sh_gate_w, persistent=False)


@dataclass
class Qwen4Cache:
    max_ctx: int
    gdn_state: Dict[int, torch.Tensor]
    gdn_conv: Dict[int, torch.Tensor]
    kv_k: Dict[int, torch.Tensor]
    kv_v: Dict[int, torch.Tensor]
    ix_k: Dict[int, torch.Tensor]
    ple_hist: torch.Tensor
    ple_ctx: Tuple[int, int]
    slot_ids: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: Qwen4Config, max_ctx: int = 4096, device: Optional[torch.device] = None) -> "Qwen4Cache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        gdn_state, gdn_conv, kv_k, kv_v, ix_k = {}, {}, {}, {}, {}
        for il in range(cfg.num_hidden_layers):
            if cfg.is_full[il]:
                kv_k[il] = torch.zeros((max_ctx, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev)
                kv_v[il] = torch.zeros((max_ctx, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev)
                ix_k[il] = torch.zeros((max_ctx, cfg.indexer_head_dim), dtype=torch.float32, device=dev)
            else:
                gdn_state[il] = torch.zeros(
                    (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                    dtype=torch.float32,
                    device=dev,
                )
                gdn_conv[il] = torch.zeros((cfg.linear_conv_kernel_dim - 1, conv_dim), dtype=torch.float32, device=dev)
        ple_h_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        ple_hist = torch.zeros((ple_h_len, cfg.hc_count * cfg.hidden_size), dtype=torch.float32, device=dev)
        return cls(
            max_ctx=max_ctx,
            gdn_state=gdn_state,
            gdn_conv=gdn_conv,
            kv_k=kv_k,
            kv_v=kv_v,
            ix_k=ix_k,
            ple_hist=ple_hist,
            ple_ctx=(cfg.eos_token_id, cfg.eos_token_id),
            slot_ids=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


class Qwen4Model(nn.Module):
    """Full Qwen4-35B-A3B / Qwen3.8-Flash-Next model in PyTorch + TorchTPU + tpu-sync."""

    def __init__(
        self,
        cfg: Qwen4Config,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        lm_head: Int8LinearWeights,
        final_mixer: HcBlockWeights,
        layers: List[Qwen4LayerTrunk],
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        ple_table: SsdPleTable | DummyPleTable,
        lm_head_cm: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else embed_q.device
        self.register_buffer("embed_q", embed_q, persistent=False)
        self.register_buffer("embed_scale", embed_scale, persistent=False)
        self.lm_head = lm_head
        if lm_head_cm is not None:
            self.register_buffer("lm_head_cm", lm_head_cm, persistent=False)
        else:
            self.lm_head_cm = None
        self.final_mixer = final_mixer
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        self.ple_table = ple_table
        n_pin = expert_pool.pinned_slots // cfg.num_experts if cfg.num_experts > 0 else 0
        self._pinned_base_t: Dict[int, torch.Tensor] = {
            il: torch.tensor([il * cfg.num_experts], dtype=torch.int32, device=self.device)
            for il in range(n_pin)
        }

    def create_cache(self, max_ctx: int = 4096) -> Qwen4Cache:
        return Qwen4Cache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _run_ple(
        self, layer: Qwen4LayerTrunk, h: torch.Tensor, ple_emb: torch.Tensor, cache: Qwen4Cache, vlen: int
    ) -> torch.Tensor:
        pl = layer.ple
        assert pl is not None
        cfg = self.cfg
        T = h.shape[0]
        hc, D = cfg.hc_count, cfg.hidden_size
        HD = hc * D
        K_c, dil = cfg.ple_conv_kernel_size, cfg.ngram_size
        H_len = (K_c - 1) * dil

        ple_key = pl.key_proj(ple_emb).reshape(T, hc, D)
        key_n = _rms_norm_1pw(ple_key, pl.norm_key.reshape(1, hc, D), cfg.rms_norm_eps)
        ple_val = pl.value_proj(ple_emb)
        q_n = _rms_norm_1pw(h, pl.norm_query.reshape(1, hc, D), cfg.rms_norm_eps)

        dot = torch.sum(key_n * q_n, dim=-1) / math.sqrt(D)
        gate = torch.sqrt(torch.clamp(torch.abs(dot), min=1e-6)) * torch.sign(dot)
        gv = torch.sigmoid(gate).unsqueeze(-1) * ple_val.unsqueeze(1)
        gvn = _rms_norm_1pw(gv, pl.norm_conv.reshape(1, hc, D), cfg.rms_norm_eps).reshape(T, HD)

        ext = torch.cat([cache.ple_hist, gvn], dim=0)
        acc = torch.zeros((T, HD), dtype=torch.float32, device=self.device)
        for j in range(K_c):
            start = j * dil
            acc = acc + ext[start : start + T] * pl.conv1d[:, j].unsqueeze(0)
        cache.ple_hist = ext[vlen : vlen + H_len].clone()
        return h + gv + F.silu(acc).reshape(T, hc, D)

    def _run_gdn(
        self, layer: Qwen4LayerTrunk, il: int, h: torch.Tensor, cache: Qwen4Cache, vlen: int
    ) -> torch.Tensor:
        cfg = self.cfg
        from siphon.kernels import is_fast_mode, qwen4_gdn_block_fast

        if is_fast_mode() and self.device.type == "tpu":
            h_new, new_conv, new_st = qwen4_gdn_block_fast(
                h, layer, cache.gdn_conv[il], cache.gdn_state[il], cfg, valid_len=vlen
            )
            cache.gdn_conv[il] = new_conv
            cache.gdn_state[il] = new_st
            return h_new

        T = h.shape[0]
        hc, D = cfg.hc_count, cfg.hidden_size
        hk, hv, S = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
        qk_dim, v_dim = hk * S, hv * S
        gdn_rep = hv // hk
        eps = cfg.rms_norm_eps

        x, raw = layer.hc_attn.read(h, hc, D, eps)
        assert raw is not None
        qkv = layer.in_proj_qkv(x)
        z = layer.in_proj_z(x)
        a = bf16_matmul_f32(x, layer.in_proj_a.t())
        b = bf16_matmul_f32(x, layer.in_proj_b.t())

        ext = torch.cat([cache.gdn_conv[il], qkv], dim=0)
        cw = layer.conv1d
        conv_out = (
            ext[0:T] * cw[:, 0].unsqueeze(0)
            + ext[1 : T + 1] * cw[:, 1].unsqueeze(0)
            + ext[2 : T + 2] * cw[:, 2].unsqueeze(0)
            + ext[3 : T + 3] * cw[:, 3].unsqueeze(0)
        )
        cache.gdn_conv[il] = ext[vlen : vlen + 3].clone()
        conv_act = F.silu(conv_out)

        q = conv_act[:, :qk_dim].reshape(T, hk, S)
        k = conv_act[:, qk_dim : 2 * qk_dim].reshape(T, hk, S)
        v = conv_act[:, 2 * qk_dim :].reshape(T, hv, S)

        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + eps)

        if cfg.gdn_modulo_heads:
            q_exp = q.repeat(1, gdn_rep, 1)  # [T, hv, S], modulo pairing kh = h % hk
            k_exp = k.repeat(1, gdn_rep, 1)
        else:
            q_exp = q.repeat_interleave(gdn_rep, dim=1)  # [T, hv, S]
            k_exp = k.repeat_interleave(gdn_rep, dim=1)

        ssm_a = -torch.exp(layer.A_log.to(torch.float32))
        v_a = a + layer.dt_bias.to(torch.float32).unsqueeze(0)
        sp = torch.where(v_a > 20.0, v_a, torch.log1p(torch.exp(torch.clamp(v_a, max=20.0))))
        log_g = sp * ssm_a.unsqueeze(0)         # [T, hv]
        beta = torch.sigmoid(b)                 # [T, hv]

        inv_sqrt_s = 1.0 / math.sqrt(S)
        st = cache.gdn_state[il]  # [hv, S_k, S_v]
        g = torch.exp(log_g)  # [T, hv]
        outs = []
        for t in range(T):
            qt = q_exp[t]  # [hv, S]
            kt = k_exp[t]
            vt = v[t]
            gt = g[t]      # [hv]
            bt = beta[t]
            kv = (st * kt.unsqueeze(-1)).sum(dim=1)
            delta = (vt - gt.unsqueeze(-1) * kv) * bt.unsqueeze(-1)
            st = gt[:, None, None] * st + kt.unsqueeze(-1) * delta.unsqueeze(1)
            ot = (st * qt.unsqueeze(-1)).sum(dim=1) * inv_sqrt_s
            outs.append(ot)
        cache.gdn_state[il] = st
        oc = torch.stack(outs, dim=0)  # [T, hv, S]

        oc_norm = _rms_norm_plain(oc, layer.gdn_norm.reshape(1, 1, S), eps) * torch.sigmoid(z.reshape(T, hv, S))
        y = layer.out_proj(oc_norm.reshape(T, v_dim))
        return _hc_inject(h, y, raw, hc)

    def _run_full_attn(
        self, layer: Qwen4LayerTrunk, il: int, h: torch.Tensor, cache: Qwen4Cache, pos_start: int
    ) -> torch.Tensor:
        cfg = self.cfg
        T = h.shape[0]
        hc, D = cfg.hc_count, cfg.hidden_size
        n_head, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = n_head // n_kv
        n_rot = cfg.n_rot
        eps = cfg.rms_norm_eps
        ix_h, ix_d, ix_b, ix_budget = (
            cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget
        )

        from siphon.kernels import (
            is_fast_mode,
            qwen4_full_attn_post_fast,
            qwen4_full_attn_pre_fast,
            sdpa_gqa_cached_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        if use_fast:
            raw, q, k, v_raw, gate_a, ix_q, ix_k_cur = qwen4_full_attn_pre_fast(h, layer, positions, cfg)
        else:
            x, raw = layer.hc_attn.read(h, hc, D, eps)
            assert raw is not None
            qg_proj = layer.q_proj(x).reshape(T, n_head, 2, hd)
            q_raw = qg_proj[:, :, 0, :]
            gate_a = qg_proj[:, :, 1, :]
            k_raw = layer.k_proj(x).reshape(T, n_kv, hd)
            v_raw = layer.v_proj(x).reshape(T, n_kv, hd)

            q = _apply_partial_rope(_rms_norm_1pw(q_raw, layer.q_norm.reshape(1, 1, hd), eps), positions, n_rot, cfg.rope_theta)
            k = _apply_partial_rope(_rms_norm_1pw(k_raw, layer.k_norm.reshape(1, 1, hd), eps), positions, n_rot, cfg.rope_theta)

            ix_qk = layer.ix_qk_proj(x)
            ix_q = _apply_partial_rope(
                _rms_norm_1pw(ix_qk[:, : ix_h * ix_d].reshape(T, ix_h, ix_d), layer.ix_q_ln.reshape(1, 1, ix_d), eps),
                positions, n_rot, cfg.rope_theta,
            )
            ix_k_cur = _apply_partial_rope(
                _rms_norm_1pw(ix_qk[:, ix_h * ix_d :].reshape(T, 1, ix_d), layer.ix_k_ln.reshape(1, 1, ix_d), eps),
                positions, n_rot, cfg.rope_theta,
            )[:, 0, :]

        kv_k = cache.kv_k[il]
        kv_v = cache.kv_v[il]
        kv_k[positions] = k.to(kv_k.dtype)
        kv_v[positions] = v_raw.to(kv_v.dtype)
        cache.ix_k[il][positions] = ix_k_cur

        kv_len = pos_start + T
        cap = kv_k.shape[0]
        slot_ids = cache.slot_ids

        if kv_len <= ix_budget and use_fast:
            attn_out = sdpa_gqa_cached_fast(
                q, kv_k, kv_v, positions, slot_ids, is_swa=False, scale=1.0 / math.sqrt(hd)
            ).reshape(T, n_head, hd)
            return qwen4_full_attn_post_fast(h, attn_out, gate_a, raw, layer, cfg)
        else:
            causal = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
            if kv_len > ix_budget:
                n_blocks = cap // ix_b
                k_blk = cache.ix_k[il][: n_blocks * ix_b].reshape(n_blocks, ix_b, ix_d).mean(dim=1)
                blk_scores = torch.sum(F.relu(bf16_einsum_f32("thd,bd->thb", ix_q, k_blk)), dim=1)
                blk_pos = (torch.arange(n_blocks, dtype=torch.long, device=self.device) + 1) * ix_b - 1
                blk_scores = torch.where(blk_pos.unsqueeze(0) <= positions.unsqueeze(1), blk_scores, torch.full_like(blk_scores, -1e30))
                k_sel = min(n_blocks, ix_budget // ix_b)
                _, top_b = torch.topk(blk_scores, k_sel, dim=-1)
                sel_blk = torch.zeros((T, n_blocks), dtype=torch.bool, device=self.device)
                sel_blk.scatter_(1, top_b, True)
                sel_tok = sel_blk.repeat_interleave(ix_b, dim=1)
                if sel_tok.shape[1] < cap:
                    pad = torch.ones((T, cap - sel_tok.shape[1]), dtype=torch.bool, device=self.device)
                    sel_tok = torch.cat([sel_tok, pad], dim=1)
                tail_start = (positions // ix_b) * ix_b
                in_tail = (slot_ids.unsqueeze(0) >= tail_start.unsqueeze(1)) & causal
                use_sparse = (positions >= ix_budget).unsqueeze(1)
                attn_mask = torch.where(use_sparse, (sel_tok | in_tail) & causal, causal)
            else:
                attn_mask = causal

            q_g = q.reshape(T, n_kv, n_rep, hd)
            scores = bf16_einsum_f32("tgrd,sgd->tgrs", q_g, kv_k).reshape(T, n_head, cap) / math.sqrt(hd)
            scores = torch.where(attn_mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
            probs = torch.softmax(scores, dim=-1)
            attn_out = bf16_einsum_f32(
                "tgrs,sgd->tgrd",
                probs.reshape(T, n_kv, n_rep, cap),
                kv_v,
            ).reshape(T, n_head, hd)

        attn_out = (attn_out * torch.sigmoid(gate_a)).reshape(T, n_head * hd)
        y = layer.o_proj(attn_out)
        return _hc_inject(h, y, raw, hc)

    def _eval_moe_tokens(
        self, x_moe: torch.Tensor, slot_mat: List[List[int]], top_w: torch.Tensor
    ) -> torch.Tensor:
        return eval_int4_g64_moe_chunk(
            self.expert_pool.hbm_pool,
            x_moe,
            slot_mat,
            top_w,
            self.expert_layout,
            chunk_k=self.cfg.num_experts_per_tok,
        )

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Qwen4Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids_list = [int(t) for t in token_ids]
        T = len(ids_list)
        vlen = T if valid_len is None else int(valid_len)
        ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
        pos_start = cache.seq_len
        cfg = self.cfg
        hc, D = cfg.hc_count, cfg.hidden_size

        from siphon.kernels import (
            is_fast_mode,
            pallas_int8_colmajor_gemv_fast,
            qwen4_gdn_pinned_decode_fast,
            qwen4_gdn_to_router_fast,
            qwen4_hc_inject_fast,
            qwen4_router_shared_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        use_cm = use_fast and bool(self.expert_layout.get("colmajor", False))

        x0 = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        h = x0.unsqueeze(1).expand(T, hc, D).clone()
        record_layer("embed", h)

        ple_emb_np, new_ple_ctx = self.ple_table.gather(ids_list[:vlen], cache.ple_ctx)
        if vlen < T:
            pad_ple = np.zeros((T - vlen, cfg.ple_embed_dim), dtype=np.float32)
            ple_emb_np = np.concatenate([ple_emb_np, pad_ple], axis=0)
        ple_emb = torch.from_numpy(ple_emb_np).to(device=self.device, dtype=torch.float32)
        cache.ple_ctx = new_ple_ctx

        for il in range(cfg.num_hidden_layers):
            layer: Qwen4LayerTrunk = self.layers[il]
            if layer.ple is not None:
                h = self._run_ple(layer, h, ple_emb, cache, vlen)

            # Zero-D2H-sync single-graph whole-layer decode for permanently pinned GDN layers!
            base_off_t = self._pinned_base_t.get(il) if (T == 1 and use_cm) else None
            if base_off_t is not None and not layer.is_full:
                pin_out = qwen4_gdn_pinned_decode_fast(
                    h, layer, cache.gdn_conv[il], cache.gdn_state[il],
                    self.expert_pool.hbm_pool, base_off_t, self.expert_layout, cfg,
                )
                if pin_out is not None:
                    h, cache.gdn_conv[il], cache.gdn_state[il] = pin_out
                    self.expert_pool.telemetry.total_lookups += cfg.num_experts_per_tok
                    self.expert_pool.telemetry.hbm_hits += cfg.num_experts_per_tok
                    record_layer(f"layer.{il:02d}", h)
                    continue

            if use_fast and not layer.is_full:
                h, cache.gdn_conv[il], cache.gdn_state[il], x_moe, raw_moe, top_w, top_idx, sh_out = (
                    qwen4_gdn_to_router_fast(h, layer, cache.gdn_conv[il], cache.gdn_state[il], cfg, valid_len=vlen)
                )
            else:
                if layer.is_full:
                    h = self._run_full_attn(layer, il, h, cache, pos_start)
                else:
                    h = self._run_gdn(layer, il, h, cache, vlen)

                if use_fast:
                    x_moe, raw_moe, top_w, top_idx, sh_out = qwen4_router_shared_fast(h, layer, cfg)
                else:
                    x_moe, raw_moe = layer.hc_mlp.read(h, hc, D, cfg.rms_norm_eps)
                    assert raw_moe is not None
                    r_logits = bf16_matmul_f32(x_moe, layer.router_w.t())
                    probs = torch.softmax(r_logits, dim=-1)
                    top_w, top_idx = torch.topk(probs, cfg.num_experts_per_tok, dim=-1)
                    if cfg.norm_topk_prob:
                        top_w = top_w / (torch.sum(top_w, dim=-1, keepdim=True) + 1e-20)

                    sh_act = F.silu(layer.sh_gate(x_moe)) * layer.sh_up(x_moe)
                    sh_y = layer.sh_down(sh_act)
                    sg = (x_moe * layer.sh_gate_w.to(torch.float32).unsqueeze(0)).sum(dim=-1)
                    sh_out = sh_y * torch.sigmoid(sg).unsqueeze(-1)

            layer_base = il * cfg.num_experts
            if T == 1:
                e_list = top_idx[0].tolist()
                flat_slots = self.expert_pool.ensure_resident_batch([layer_base + int(e) for e in e_list])
                routed = self._eval_moe_tokens(x_moe, [flat_slots], top_w)
            else:
                top_idx_np = top_idx[:vlen].cpu().numpy()
                routed_parts = []
                step_t = max(1, min(vlen, max(1, self.expert_pool.hbm_slots // cfg.num_experts_per_tok)))
                for t0 in range(0, vlen, step_t):
                    t1 = min(vlen, t0 + step_t)
                    sub_idx = top_idx_np[t0:t1]
                    flat_gids = [layer_base + int(e) for e in sub_idx.reshape(-1)]
                    flat_slots = self.expert_pool.ensure_resident_batch(flat_gids)
                    slot_mat = [
                        flat_slots[r * cfg.num_experts_per_tok : (r + 1) * cfg.num_experts_per_tok]
                        for r in range(t1 - t0)
                    ]
                    routed_parts.append(self._eval_moe_tokens(x_moe[t0:t1], slot_mat, top_w[t0:t1]))
                routed = routed_parts[0] if len(routed_parts) == 1 else torch.cat(routed_parts, dim=0)
                if vlen < T:
                    pad_z = torch.zeros((T - vlen, D), dtype=routed.dtype, device=self.device)
                    routed = torch.cat([routed, pad_z], dim=0)
            if use_fast:
                h = qwen4_hc_inject_fast(h, routed, sh_out, raw_moe, hc)
            else:
                h = _hc_inject(h, routed + sh_out, raw_moe, hc)
            record_layer(f"layer.{il:02d}", h)

        cache.seq_len += vlen
        h_sel = h[vlen - 1 : vlen] if return_last_only else h[:vlen]
        x_final, _ = self.final_mixer.read(h_sel, hc, D, cfg.rms_norm_eps)
        if use_fast and self.lm_head_cm is not None:
            if int(x_final.shape[0]) == 1:
                pal = pallas_int8_colmajor_gemv_fast(x_final, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                if pal is not None:
                    return pal
            return bf16_matmul_f32(x_final, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        return self.lm_head(x_final)

    @classmethod
    def from_safetensors(
        cls,
        model_dir: str | Path,
        *,
        hbm_expert_gb: float = 7.0,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Qwen4Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        model_dir = Path(model_dir)
        reader = SafetensorsModelReader(model_dir)
        cfg = Qwen4Config.from_hf_config(reader.config)
        from siphon.kernels import is_fast_mode

        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(
            2 * cfg.moe_intermediate_size, cfg.hidden_size, cfg.hidden_size, cfg.moe_intermediate_size
        )
        layout = qwen4_expert_layout(cfg.hidden_size, cfg.moe_intermediate_size, colmajor=use_cm)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_hidden_layers * cfg.num_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Qwen4 from {model_dir} on {dev} "
            f"(INT4-g64 slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)} / {total_experts} experts)"
        )

        expert_cache_dir = Path(cache_dir) if cache_dir else (model_dir / ".siphon_int4_cache")
        expert_cache_dir.mkdir(parents=True, exist_ok=True)

        def load_int8(name: str) -> Int8LinearWeights:
            q_np, s_np = quantize_int8_rowwise_np(reader.get_f32(name))
            return Int8LinearWeights(
                torch.from_numpy(q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s_np).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.bfloat16)

        def load_hc(prefix: str, has_inject: bool = True) -> HcBlockWeights:
            return HcBlockWeights(
                hc_norm=load_f32(f"{prefix}.hc_norm.weight"),
                down=load_int8(f"{prefix}.input_mix_weight_down.weight"),
                up=load_int8(f"{prefix}.input_mix_weight_up.weight"),
                inject=load_int8(f"{prefix}.block_inject_weight.weight") if has_inject else None,
            )

        emb_q_np, emb_s_np = quantize_int8_rowwise_np(reader.get_f32("model.language_model.embed_tokens.weight"))
        embed_q = torch.from_numpy(emb_q_np).to(device=dev, dtype=torch.int8)
        embed_scale = torch.from_numpy(emb_s_np).to(device=dev, dtype=torch.float32)
        from siphon.kernels import is_fast_mode, pallas_int8_colmajor_pad_out

        lm_q_np, lm_s_np = quantize_int8_rowwise_np(reader.get_f32("lm_head.weight"))
        lm_head_cm = None
        if is_fast_mode() and dev.type == "tpu" and (cfg.hidden_size % 128 == 0):
            o_pad = pallas_int8_colmajor_pad_out(cfg.vocab_size)
            cm_np = np.zeros((cfg.hidden_size, o_pad), dtype=np.int8)
            cm_np[:, : cfg.vocab_size] = lm_q_np.T
            lm_head_cm = torch.from_numpy(cm_np).to(device=dev, dtype=torch.int8)
            del cm_np
            lm_head = Int8LinearWeights(
                torch.empty((0, cfg.hidden_size), dtype=torch.int8, device=dev),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np
        else:
            lm_head = Int8LinearWeights(
                torch.from_numpy(lm_q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np
        final_mixer = load_hc("model.language_model.hyper_connection_mixer", has_inject=False)

        ple_table: SsdPleTable | DummyPleTable = DummyPleTable(cfg)
        layers: List[Qwen4LayerTrunk] = []
        for il in range(cfg.num_hidden_layers):
            p = f"model.language_model.layers.{il}"
            is_full = cfg.is_full[il]
            hc_attn = load_hc(f"{p}.attn_hyper_connection", has_inject=True)
            hc_mlp = load_hc(f"{p}.mlp_hyper_connection", has_inject=True)

            mixer_params: Dict[str, object] = {}
            if is_full:
                pa = f"{p}.self_attn"
                mixer_params["q_proj"] = load_int8(f"{pa}.q_proj.weight")
                mixer_params["k_proj"] = load_int8(f"{pa}.k_proj.weight")
                mixer_params["v_proj"] = load_int8(f"{pa}.v_proj.weight")
                mixer_params["o_proj"] = load_int8(f"{pa}.o_proj.weight")
                mixer_params["q_norm"] = load_f32(f"{pa}.q_norm.weight")
                mixer_params["k_norm"] = load_f32(f"{pa}.k_norm.weight")
                mixer_params["ix_qk_proj"] = load_int8(f"{pa}.indexer.index_qk_proj.weight")
                mixer_params["ix_q_ln"] = load_f32(f"{pa}.indexer.q_layernorm.weight")
                mixer_params["ix_k_ln"] = load_f32(f"{pa}.indexer.k_layernorm.weight")
            else:
                pg = f"{p}.linear_attn"
                mixer_params["in_proj_qkv"] = load_int8(f"{pg}.in_proj_qkv.weight")
                mixer_params["in_proj_z"] = load_int8(f"{pg}.in_proj_z.weight")
                mixer_params["out_proj"] = load_int8(f"{pg}.out_proj.weight")
                mixer_params["in_proj_a"] = load_bf16(f"{pg}.in_proj_a.weight")
                mixer_params["in_proj_b"] = load_bf16(f"{pg}.in_proj_b.weight")
                conv_w = reader.get_f32(f"{pg}.conv1d.weight").reshape(-1, cfg.linear_conv_kernel_dim)
                mixer_params["conv1d"] = torch.from_numpy(conv_w).to(device=dev, dtype=torch.float32)
                mixer_params["A_log"] = load_f32(f"{pg}.A_log")
                mixer_params["dt_bias"] = load_f32(f"{pg}.dt_bias")
                mixer_params["gdn_norm"] = load_f32(f"{pg}.norm.weight")

            pm = f"{p}.mlp"
            router_w = load_bf16(f"{pm}.gate.weight")
            sh_gate = load_int8(f"{pm}.shared_expert.gate_proj.weight")
            sh_up = load_int8(f"{pm}.shared_expert.up_proj.weight")
            sh_down = load_int8(f"{pm}.shared_expert.down_proj.weight")
            sh_gate_w = load_f32(f"{pm}.shared_expert_gate.weight").reshape(-1)

            ple_mod = None
            if cfg.has_ple(il) and reader.has_tensor(f"{p}.ple.key_proj.weight"):
                pp = f"{p}.ple"
                ple_conv = reader.get_f32(f"{pp}.conv1d.weight").reshape(-1, cfg.ple_conv_kernel_size)
                ple_mod = Qwen4PleWeights(
                    key_proj=load_int8(f"{pp}.key_proj.weight"),
                    value_proj=load_int8(f"{pp}.value_proj.weight"),
                    conv1d=torch.from_numpy(ple_conv).to(device=dev, dtype=torch.float32),
                    norm_key=load_f32(f"{pp}.norm_key.weight"),
                    norm_query=load_f32(f"{pp}.norm_query.weight"),
                    norm_conv=load_f32(f"{pp}.norm_conv.weight"),
                )
                ple_table = SsdPleTable(reader, il, cfg)

            layers.append(
                Qwen4LayerTrunk(
                    is_full=is_full,
                    hc_attn=hc_attn,
                    hc_mlp=hc_mlp,
                    mixer_params=mixer_params,
                    router_w=router_w,
                    sh_gate=sh_gate,
                    sh_up=sh_up,
                    sh_down=sh_down,
                    sh_gate_w=sh_gate_w,
                    ple=ple_mod,
                )
            )
            if (il + 1) % 10 == 0:
                print(f"[siphon/torch]   loaded Qwen4 dense trunk layer {il+1}/{cfg.num_hidden_layers}")

        n_pin_layers = (
            min(cfg.num_hidden_layers, max(0, (hbm_slots - 1536) // cfg.num_experts))
            if (use_cm and dev.type == "tpu" and is_fast_mode())
            else 0
        )
        pinned_slots = n_pin_layers * cfg.num_experts
        if n_pin_layers > 0:
            print(
                f"[siphon/torch]   pinning {n_pin_layers}/{cfg.num_hidden_layers} prefix layers "
                f"({pinned_slots} experts) in HBM for zero-D2H-sync decode",
                flush=True,
            )
        pool = TpuSyncExpertPool(
            num_layers=cfg.num_hidden_layers,
            num_experts_per_layer=cfg.num_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid="qwen4_35b_a3b_cm" if use_cm else "qwen4_35b_a3b",
            ssd_slab_path=expert_cache_dir / ("experts_cm.slab" if use_cm else "experts.slab"),
            pinned_slots=pinned_slots,
            device=dev,
        )

        if not pool.warm_booted:
            cache_sfx = "_cm" if use_cm else ""
            for il in range(cfg.num_hidden_layers):
                cache_file = expert_cache_dir / f"layer_{il:02d}_int4g64{cache_sfx}.npy"
                packed = None
                if cache_file.exists():
                    cand = np.load(cache_file)
                    if cand.shape == (cfg.num_experts, slot_rows, slot_cols):
                        packed = cand
                if packed is None:
                    pm = f"model.language_model.layers.{il}.mlp.experts"
                    gu_all = reader.get_f32(f"{pm}.gate_up_proj")
                    dn_all = reader.get_f32(f"{pm}.down_proj")
                    packed = pack_qwen4_layer_int4_g64_batch(gu_all, dn_all, layout)
                    np.save(cache_file, packed)
                    del gu_all, dn_all
                gids = [pool.global_id(il, e) for e in range(cfg.num_experts)]
                pool.populate_batch(gids, packed)
                del packed
                if (il + 1) % 10 == 0 or il == cfg.num_hidden_layers - 1:
                    print(f"[siphon/torch]   packed Qwen4 INT4-g64 experts layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        pool.finalize_loading()
        reader.close()
        sync_device(dev)
        print(
            f"[siphon/torch] Qwen4 ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            lm_head=lm_head,
            final_mixer=final_mixer,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            ple_table=ple_table,
            lm_head_cm=lm_head_cm,
            device=dev,
        )

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        hbm_expert_gb: float = 6.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Qwen4Model":
        """Load Qwen3.8-Flash-Next (qwen4exp) from multi-shard GGUF with 3-tier HBM/DRAM/SSD expert pool."""
        from siphon.gguf_io import GgufModelReader

        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        reader = GgufModelReader(gguf_path)
        cfg = Qwen4Config.from_gguf_meta(reader)
        from siphon.kernels import is_fast_mode

        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(
            2 * cfg.moe_intermediate_size, cfg.hidden_size, cfg.hidden_size, cfg.moe_intermediate_size
        )
        layout = qwen4_expert_layout(cfg.hidden_size, cfg.moe_intermediate_size, colmajor=use_cm)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_hidden_layers * cfg.num_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Qwen4/Qwen3.8 GGUF ({reader.arch}) from {gguf_path} on {dev} "
            f"(L={cfg.num_hidden_layers}, D={cfg.hidden_size}, E={cfg.num_experts}, K={cfg.num_experts_per_tok}, "
            f"slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)} / {total_experts} experts)",
            flush=True,
        )

        p_path = Path(gguf_path)

        def load_int8(name: str) -> Int8LinearWeights:
            q_np, s_np = reader.get_int8(name)
            return Int8LinearWeights(
                torch.from_numpy(q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s_np).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        def load_f32_m1(name: str) -> torch.Tensor:
            # GGUF norm weights already have +1.0 baked in; subtract 1.0 for _rms_norm_1pw
            return torch.from_numpy(reader.get_f32(name) - 1.0).to(device=dev, dtype=torch.float32)

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.bfloat16)

        def load_hc(prefix: str, has_inject: bool = True) -> HcBlockWeights:
            return HcBlockWeights(
                hc_norm=load_f32_m1(f"{prefix}norm.weight"),
                down=load_int8(f"{prefix}down.weight"),
                up=load_int8(f"{prefix}up.weight"),
                inject=load_int8(f"{prefix}inject.weight") if has_inject else None,
            )

        emb_q_np, emb_s_np = reader.get_int8("token_embd.weight")
        embed_q = torch.from_numpy(emb_q_np).to(device=dev, dtype=torch.int8)
        embed_scale = torch.from_numpy(emb_s_np).to(device=dev, dtype=torch.float32)
        from siphon.kernels import is_fast_mode, pallas_int8_colmajor_pad_out

        lm_head_cm = None
        if reader.has_tensor("output.weight"):
            lm_q_np, lm_s_np = reader.get_int8("output.weight")
            if is_fast_mode() and dev.type == "tpu" and (cfg.hidden_size % 128 == 0):
                o_pad = pallas_int8_colmajor_pad_out(cfg.vocab_size)
                cm_np = np.zeros((cfg.hidden_size, o_pad), dtype=np.int8)
                cm_np[:, : cfg.vocab_size] = lm_q_np.T
                lm_head_cm = torch.from_numpy(cm_np).to(device=dev, dtype=torch.int8)
                del cm_np
                lm_head = Int8LinearWeights(
                    torch.empty((0, cfg.hidden_size), dtype=torch.int8, device=dev),
                    torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
                )
            else:
                lm_head = Int8LinearWeights(
                    torch.from_numpy(lm_q_np).to(device=dev, dtype=torch.int8),
                    torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
                )
            del lm_q_np, lm_s_np
        else:
            lm_head = Int8LinearWeights(embed_q, embed_scale)
        final_mixer = load_hc("output_hc_", has_inject=False)

        ple_table: GgufPleTable | DummyPleTable = DummyPleTable(cfg)
        layers: List[Qwen4LayerTrunk] = []
        for il in range(cfg.num_hidden_layers):
            b = f"blk.{il}."
            is_full = cfg.is_full[il]
            hc_attn = load_hc(f"{b}hc_attn_", has_inject=True)
            hc_mlp = load_hc(f"{b}hc_ffn_", has_inject=True)

            mixer_params: Dict[str, object] = {}
            if is_full:
                mixer_params["q_proj"] = load_int8(f"{b}attn_q.weight")
                mixer_params["k_proj"] = load_int8(f"{b}attn_k.weight")
                mixer_params["v_proj"] = load_int8(f"{b}attn_v.weight")
                mixer_params["o_proj"] = load_int8(f"{b}attn_output.weight")
                mixer_params["q_norm"] = load_f32_m1(f"{b}attn_q_norm.weight")
                mixer_params["k_norm"] = load_f32_m1(f"{b}attn_k_norm.weight")
                ix_q = reader.get_f32(f"{b}indexer.q_proj.weight")
                ix_k = reader.get_f32(f"{b}indexer.k_proj.weight")
                ix_q_np, ix_s_np = quantize_int8_rowwise_np(np.concatenate([ix_q, ix_k], axis=0))
                mixer_params["ix_qk_proj"] = Int8LinearWeights(
                    torch.from_numpy(ix_q_np).to(device=dev, dtype=torch.int8),
                    torch.from_numpy(ix_s_np).to(device=dev, dtype=torch.float32),
                )
                mixer_params["ix_q_ln"] = load_f32_m1(f"{b}indexer.q_norm.weight")
                mixer_params["ix_k_ln"] = load_f32_m1(f"{b}indexer.k_norm.weight")
            else:
                mixer_params["in_proj_qkv"] = load_int8(f"{b}attn_qkv.weight")
                mixer_params["in_proj_z"] = load_int8(f"{b}attn_gate.weight")
                mixer_params["out_proj"] = load_int8(f"{b}ssm_out.weight")
                mixer_params["in_proj_a"] = load_bf16(f"{b}ssm_alpha.weight")
                mixer_params["in_proj_b"] = load_bf16(f"{b}ssm_beta.weight")
                conv_w = reader.get_f32(f"{b}ssm_conv1d.weight").reshape(-1, cfg.linear_conv_kernel_dim)
                mixer_params["conv1d"] = torch.from_numpy(conv_w).to(device=dev, dtype=torch.float32)
                # GGUF ssm_a is already -exp(A_log); invert so -exp(A_log) == ssm_a
                ssm_a_np = reader.get_f32(f"{b}ssm_a").reshape(-1)
                a_log_np = np.log(np.clip(-ssm_a_np, 1e-12, None)).astype(np.float32)
                mixer_params["A_log"] = torch.from_numpy(a_log_np).to(device=dev, dtype=torch.float32)
                mixer_params["dt_bias"] = load_f32(f"{b}ssm_dt.bias").reshape(-1)
                mixer_params["gdn_norm"] = load_f32(f"{b}ssm_norm.weight").reshape(-1)

            router_w = load_bf16(f"{b}ffn_gate_inp.weight")
            sh_gate = load_int8(f"{b}ffn_gate_shexp.weight")
            sh_up = load_int8(f"{b}ffn_up_shexp.weight")
            sh_down = load_int8(f"{b}ffn_down_shexp.weight")
            sh_gate_w = load_f32(f"{b}ffn_gate_inp_shexp.weight").reshape(-1)

            ple_mod = None
            if reader.has_tensor(f"{b}ple_key.weight"):
                ple_conv = reader.get_f32(f"{b}ple_conv1d.weight").reshape(-1, cfg.ple_conv_kernel_size)
                ple_mod = Qwen4PleWeights(
                    key_proj=load_int8(f"{b}ple_key.weight"),
                    value_proj=load_int8(f"{b}ple_value.weight"),
                    conv1d=torch.from_numpy(ple_conv).to(device=dev, dtype=torch.float32),
                    norm_key=load_f32_m1(f"{b}ple_norm_key.weight"),
                    norm_query=load_f32_m1(f"{b}ple_norm_query.weight"),
                    norm_conv=load_f32_m1(f"{b}ple_norm_conv.weight"),
                )
                if reader.has_tensor("per_layer_token_embd.weight"):
                    ple_table = GgufPleTable(reader, cfg)

            layers.append(
                Qwen4LayerTrunk(
                    is_full=is_full,
                    hc_attn=hc_attn,
                    hc_mlp=hc_mlp,
                    mixer_params=mixer_params,
                    router_w=router_w,
                    sh_gate=sh_gate,
                    sh_up=sh_up,
                    sh_down=sh_down,
                    sh_gate_w=sh_gate_w,
                    ple=ple_mod,
                )
            )
            if (il + 1) % 12 == 0 or il == cfg.num_hidden_layers - 1:
                print(f"[siphon/torch]   loaded Qwen4/3.8 GGUF trunk layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        def _load_gguf_expert(gid: int) -> np.ndarray:
            il = gid // cfg.num_experts
            e = gid % cfg.num_experts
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
            num_experts_per_layer=cfg.num_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"qwen4_gguf_{'cm_' if use_cm else ''}{p_path.stem[:20]}",
            on_demand_loader=_load_gguf_expert,
            ssd_loader_workers=8,
            device=dev,
        )

        # Warm-fill first min(256, hbm_slots) slots so HBM pool is non-empty and ready
        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 256))))
        # Keep reader open for on-demand SSD expert & PLE reads
        sync_device(dev)
        print(
            f"[siphon/torch] Qwen4/3.8 GGUF ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            lm_head=lm_head,
            final_mixer=final_mixer,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            ple_table=ple_table,
            lm_head_cm=lm_head_cm,
            device=dev,
        )
