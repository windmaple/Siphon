"""Tencent Hy4-Flash (`hy_v4_flash`) inference model in PyTorch + TorchTPU + google/tpu-sync.

Implements the exact Hy4-Flash architecture on TorchTPU (`device="tpu"`):
  - 42 layers, 4-stream iHC (`hc_mult=4`, `hidden_size=3072`)
  - Hybrid SWA + DSA absorbed MLA with interleaved RoPE, `learnable_sink_param`,
    `linear_gate` sigmoid output gate, and `post_proj_norm`
  - 4-module SSD-streamed Engram (Q8 Engram shard: 40 rows / 4 KiB page,
    100 B/row = 4 B f32 scale + 96 B FP8 E4M3FN)
  - Layer 0 dense SwiGLU MLP (F=13824) + Layers 1..41 square LatentMoE (`L=1536`, 512 experts,
    top-8, sigmoid + `e_score_correction_bias`, `swiglu_limit`, SmoothQuant `sq` folded at load
    time into INT4-g64 slots in 3-tier TpuSyncExpertPool + 1 shared expert + `combine_output_norm`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    pack_pair_int4_g64_prequant,
    pair_int4_g64_layout,
)
from siphon.sk_container_io import SkContainerReader, dequant_sk_to_int4_g64
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device

HY4_ENGRAM_EPS = 1.1920929e-7


@dataclass
class Hy4Config:
    n_layers: int = 42
    hidden_size: int = 3072
    hc: int = 4
    vocab_size: int = 128167
    rms_eps: float = 1e-6
    hc_eps: float = 1e-6
    hc_mag: float = 2.0
    q_lora: int = 1536
    kv_lora: int = 512
    qk_nope: int = 128
    qk_rope: int = 64
    qk_head: int = 192
    v_head: int = 128
    window: int = 2048
    kpool: int = 8
    index_topk: int = 2048
    n_idx_head: int = 4
    idx_dim: int = 128
    swiglu_limit: float = 7.0
    routed_scale: float = 2.5
    n_experts: int = 512
    top_k: int = 8
    latent_dim: int = 1536
    heads_sparse: int = 32
    heads_swa: int = 32
    theta_sparse: float = 1000000.0
    theta_swa: float = 100000.0
    eos_token_id: int = 120020
    is_swa: List[bool] = field(default_factory=list)
    engram_layers: List[int] = field(default_factory=list)
    engram_n_gram: int = 3
    engram_n_head: int = 8
    engram_pad_id: int = 0
    engram_token_map: List[int] = field(default_factory=list)
    engram_mult: List[int] = field(default_factory=list)
    engram_primes: List[int] = field(default_factory=list)
    engram_offs: List[int] = field(default_factory=list)

    @classmethod
    def from_manifest(cls, manifest: dict) -> "Hy4Config":
        cfg = manifest.get("config", {})
        tc = cfg.get("text_config", cfg)
        em = manifest.get("engram_meta", {})
        rp = tc.get("rope_parameters", {})
        n_layers = int(tc.get("num_hidden_layers", 42))
        lt = tc.get("layer_types", [])
        is_swa = [str(x) == "sliding_attention" for x in lt] if lt else [False] * n_layers
        return cls(
            n_layers=n_layers,
            hidden_size=int(tc.get("hidden_size", 3072)),
            hc=int(tc.get("hc_mult", 4)),
            vocab_size=int(tc.get("vocab_size", 128167)),
            rms_eps=float(tc.get("rms_norm_eps", 1e-6)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            hc_mag=float(tc.get("hc_magnitude", 2.0)),
            q_lora=int(tc.get("q_lora_rank", 1536)),
            kv_lora=int(tc.get("kv_lora_rank", 512)),
            qk_nope=int(tc.get("qk_nope_head_dim", 128)),
            qk_rope=int(tc.get("qk_rope_head_dim", 64)),
            qk_head=int(tc.get("qk_head_dim", 192)),
            v_head=int(tc.get("v_head_dim", 128)),
            window=int(tc.get("sliding_window", 2048)),
            kpool=int(tc.get("compressed_indexer_compress_ratio", 8)),
            index_topk=int(tc.get("index_topk", 2048)),
            n_idx_head=int(tc.get("compressed_indexer_num_attention_heads", 4)),
            idx_dim=int(tc.get("compressed_indexer_head_dim", 128)),
            swiglu_limit=float(tc.get("swiglu_limit", 7.0)),
            routed_scale=float(tc.get("routed_scaling_factor", 2.5)),
            n_experts=int(tc.get("n_routed_experts", 512)),
            top_k=int(tc.get("num_experts_per_tok", 8)),
            latent_dim=int(tc.get("moe_intermediate_size", 1536)),
            heads_sparse=int(tc.get("num_attention_heads", 32)),
            heads_swa=int(tc.get("swa_num_attention_heads", 32)),
            theta_sparse=float(rp.get("deepseek_sparse_attention", {}).get("rope_theta", 1000000.0)),
            theta_swa=float(rp.get("sliding_attention", {}).get("rope_theta", 100000.0)),
            eos_token_id=int(tc.get("eos_token_id", cfg.get("eos_token_id", 120020))),
            is_swa=is_swa,
            engram_layers=[int(v) for v in em.get("ple_layers", [])],
            engram_n_gram=int(em.get("ple_ngram_size", 3)),
            engram_n_head=int(em.get("ple_heads_per_ngram", 8)),
            engram_pad_id=int(em.get("engram_pad_id", 0)),
            engram_token_map=[int(v) for v in em.get("engram_token_map", [])],
            engram_mult=[int(v) for v in em.get("ple_layer_multipliers", [])],
            engram_primes=[int(v) for v in em.get("ple_head_vocab_sizes", [])],
            engram_offs=[int(v) for v in em.get("ple_head_offsets", [])],
        )


class Hy4EngramTable:
    """Direct SSD `os.pread` reader for the Hy4-Flash Q8 Engram shard (40 rows/page, 100 B/row)."""

    def __init__(self, engram_path: Optional[Path], cfg: Hy4Config):
        self.cfg = cfg
        self.n_cols = (cfg.engram_n_gram - 1) * cfg.engram_n_head
        self.token_map = np.asarray(cfg.engram_token_map, dtype=np.int64)
        self.mult = np.asarray(cfg.engram_mult, dtype=np.uint64)
        self.primes = np.asarray(cfg.engram_primes, dtype=np.uint64)
        self.offs = np.asarray(cfg.engram_offs, dtype=np.uint64)
        self.pad_cid = int(self.token_map[cfg.engram_pad_id]) if len(self.token_map) > cfg.engram_pad_id else 0
        self._reader: Optional[SkContainerReader] = None
        self._sec4_off = 0
        if engram_path is not None and engram_path.exists():
            self._reader = SkContainerReader(engram_path)
            self._sec4_off = self._reader.sections[4].file_offset

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def gather_module(
        self, mod: int, token_ids: Sequence[int], ctx: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (rows [T, 16, 96] float32, valid [T, 16] float32) for Engram module `mod`."""
        T = len(token_ids)
        n_cols = self.n_cols
        rows_out = np.zeros((T, n_cols, 96), dtype=np.float32)
        valid = np.ones((T, n_cols), dtype=np.float32)
        if self._reader is None or len(self.token_map) == 0:
            return rows_out, np.zeros((T, n_cols), dtype=np.float32)

        m_base = mod * self.cfg.engram_n_gram
        p_base = mod * n_cols
        m0, m1, m2 = self.mult[m_base], self.mult[m_base + 1], self.mult[m_base + 2]
        primes = self.primes[p_base : p_base + n_cols]
        offs = self.offs[p_base : p_base + n_cols]
        nh = self.cfg.engram_n_head
        hist = [ctx[0], ctx[1]] + [int(t) for t in token_ids]

        def _cid(t: int) -> int:
            if t < 0 or t >= len(self.token_map):
                return -1
            return int(self.token_map[t])

        fd = self._reader.fd
        sec4 = self._sec4_off
        for i in range(T):
            c0 = _cid(hist[i + 2])
            dead = c0 < 0
            t0 = np.uint64(self.pad_cid if dead else c0)
            c1 = _cid(hist[i + 1])
            c2 = _cid(hist[i])
            t1 = np.uint64(self.pad_cid if c1 < 0 else c1)
            t2 = np.uint64(self.pad_cid if c2 < 0 else c2)
            r1 = (t0 * m0) ^ (t1 * m1)
            r2 = r1 ^ (t2 * m2)
            if dead:
                valid[i, :] = 0.0
            for h in range(nh):
                gid1 = int(r1 % primes[h] + offs[h])
                gid2 = int(r2 % primes[nh + h] + offs[nh + h])
                for col, gid in ((h, gid1), (nh + h, gid2)):
                    page = gid // 40
                    slot = gid % 40
                    raw = os.pread(fd, 100, sec4 + page * 4096 + slot * 100)
                    sc = np.frombuffer(raw[:4], dtype=np.float32)[0]
                    q8 = np.frombuffer(raw[4:100], dtype=np.int8)
                    rows_out[i, col] = q8.astype(np.float32) * sc
        return rows_out, valid


def _rms_norm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    y = xf * inv
    return y * w.to(torch.float32) if w is not None else y


def _apply_interleaved_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.arange(0, d, 2, dtype=torch.float32, device=x.device)
    freqs = 1.0 / (theta ** (idx / float(d)))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
    cos, sin = torch.cos(angles), torch.sin(angles)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    xe, xo = x[..., 0::2], x[..., 1::2]
    return torch.stack([xe * cos - xo * sin, xo * cos + xe * sin], dim=-1).reshape_as(x)


class Int8Lin(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class Hy4Layer(nn.Module):
    def __init__(
        self,
        is_swa: bool,
        is_moe: bool,
        engram_mod: int,
        mods: nn.ModuleDict,
        bufs: Dict[str, torch.Tensor],
    ):
        super().__init__()
        self.is_swa = is_swa
        self.is_moe = is_moe
        self.engram_mod = engram_mod
        self.mods = mods
        for k, v in bufs.items():
            self.register_buffer(k, v, persistent=False)


@dataclass
class Hy4Cache:
    max_ctx: int
    mla_kv: List[torch.Tensor]  # [cap, kv_lora + qk_rope]
    slot_ids_swa: torch.Tensor
    slot_ids_full: torch.Tensor
    engram_ctx: Tuple[int, int] = (-1, -1)
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: Hy4Config, max_ctx: int = 2048, device: Optional[torch.device] = None) -> "Hy4Cache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        kv_list = []
        for il in range(cfg.n_layers):
            cap = cfg.window if cfg.is_swa[il] else max_ctx
            kv_list.append(torch.zeros((cap, cfg.kv_lora + cfg.qk_rope), dtype=kv_dtype, device=dev))
        return cls(
            max_ctx=max_ctx,
            mla_kv=kv_list,
            slot_ids_swa=torch.arange(cfg.window, dtype=torch.long, device=dev),
            slot_ids_full=torch.arange(max_ctx, dtype=torch.long, device=dev),
            engram_ctx=(-1, -1),
            seq_len=0,
        )


class Hy4FlashModel(nn.Module):
    """Full Tencent Hy4-Flash model on TorchTPU + google/tpu-sync."""

    def __init__(
        self,
        cfg: Hy4Config,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        hc_head_fn: torch.Tensor,
        hc_head_scale: torch.Tensor,
        hc_head_base: torch.Tensor,
        final_norm: torch.Tensor,
        lm_head: Int8Lin,
        layers: List[Hy4Layer],
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        engram_table: Hy4EngramTable,
        lm_head_cm: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else embed_q.device
        self.register_buffer("embed_q", embed_q, persistent=False)
        self.register_buffer("embed_scale", embed_scale, persistent=False)
        self.register_buffer("hc_head_fn", hc_head_fn, persistent=False)
        self.register_buffer("hc_head_scale", hc_head_scale, persistent=False)
        self.register_buffer("hc_head_base", hc_head_base, persistent=False)
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.lm_head = lm_head
        if lm_head_cm is not None:
            self.register_buffer("lm_head_cm", lm_head_cm, persistent=False)
        else:
            self.lm_head_cm = None
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        self.engram_table = engram_table

    def create_cache(self, max_ctx: int = 2048) -> Hy4Cache:
        return Hy4Cache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _hc_pre(self, x: torch.Tensor, fn: torch.Tensor, sc: torch.Tensor, base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        T = x.shape[0]
        fl = _rms_norm(x.reshape(T, cfg.hc * cfg.hidden_size), None, cfg.rms_eps)
        mix = bf16_matmul_f32(fl, fn.t())  # [T, 2*HC]
        pre = torch.sigmoid(mix[:, : cfg.hc] * sc[0] + base[: cfg.hc].unsqueeze(0)) + cfg.hc_eps
        post = cfg.hc_mag * torch.sigmoid(mix[:, cfg.hc :] * sc[1] + base[cfg.hc :].unsqueeze(0)) + cfg.hc_eps
        cur = (pre.unsqueeze(-1) * x).sum(dim=1)
        return cur, post

    def _apply_engram(
        self, layer: Hy4Layer, x: torch.Tensor, token_ids: Sequence[int], ctx: Tuple[int, int], vlen: int
    ) -> torch.Tensor:
        T = x.shape[0]
        H = self.cfg.hidden_size
        rows_np, valid_np = self.engram_table.gather_module(layer.engram_mod, token_ids[:vlen], ctx)
        if vlen < T:
            rows_np = np.concatenate([rows_np, np.zeros((T - vlen, 16, 96), dtype=np.float32)], axis=0)
            valid_np = np.concatenate([valid_np, np.zeros((T - vlen, 16), dtype=np.float32)], axis=0)
        rows = torch.from_numpy(rows_np).to(self.device)    # [T, 16, 96]
        valid = torch.from_numpy(valid_np).to(self.device)  # [T, 16]

        lnw = layer.get_buffer("eng_lnw").reshape(1, 16, 96)
        r = (_rms_norm(rows, lnw, HY4_ENGRAM_EPS) * valid.unsqueeze(-1)).reshape(T, 1536)

        val = layer.mods["eng_v"](r) + layer.get_buffer("eng_vb").unsqueeze(0)
        val_n = _rms_norm(val, layer.get_buffer("eng_pre_gamma"), HY4_ENGRAM_EPS)  # [T, H]
        any_v = (valid.sum(dim=-1, keepdim=True) > 0).to(torch.float32)           # [T, 1]

        out_streams = []
        for j in range(self.cfg.hc):
            xs = x[:, j, :]
            key = layer.mods[f"eng_k{j}"](r) + layer.get_buffer(f"eng_kb{j}").unsqueeze(0)
            xs_n = _rms_norm(xs, layer.get_buffer(f"eng_nq{j}"), HY4_ENGRAM_EPS)
            k_n = _rms_norm(key, layer.get_buffer(f"eng_nk{j}"), HY4_ENGRAM_EPS)
            dot = torch.sum(xs_n * k_n, dim=-1, keepdim=True) / math.sqrt(float(H))
            mag = torch.sqrt(torch.clamp(torch.abs(dot), min=1e-6))
            gate = torch.sigmoid(torch.where(dot < 0, -mag, mag))  # [T, 1]
            hs = layer.get_buffer(f"eng_hs{j}").unsqueeze(0)       # [1, H]
            out_streams.append(xs + val_n * (gate + hs) * any_v)
        return torch.stack(out_streams, dim=1)

    def _run_attn(self, layer: Hy4Layer, il: int, cur: torch.Tensor, cache: Hy4Cache, pos_start: int) -> torch.Tensor:
        cfg = self.cfg
        T = cur.shape[0]
        NH = cfg.heads_swa if layer.is_swa else cfg.heads_sparse
        theta = cfg.theta_swa if layer.is_swa else cfg.theta_sparse
        m = layer.mods

        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)
        qr = _rms_norm(m["q_a_proj"](cur), layer.get_buffer("q_a_ln"), cfg.rms_eps)
        q = m["q_b_proj"](qr).reshape(T, NH, cfg.qk_head)
        q_nope = q[:, :, : cfg.qk_nope]
        q_rope = _apply_interleaved_rope(q[:, :, cfg.qk_nope :], positions, theta)

        kva = m["kv_a_proj"](cur)
        c_kv = _rms_norm(kva[:, : cfg.kv_lora], layer.get_buffer("kv_a_ln"), cfg.rms_eps)
        k_rope = _apply_interleaved_rope(kva[:, cfg.kv_lora :], positions, theta)
        kv_row = torch.cat([c_kv, k_rope], dim=-1).to(torch.float32)

        kv_cache = cache.mla_kv[il]
        cap = kv_cache.shape[0]
        slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
        if layer.is_swa:
            kv_cache[positions % cap] = kv_row.to(kv_cache.dtype)
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            mask = (key_pos >= 0) & (dist < cap)
        else:
            kv_cache[positions] = kv_row.to(kv_cache.dtype)
            mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)

        c_all = kv_cache[:, : cfg.kv_lora]
        kr_all = kv_cache[:, cfg.kv_lora :]
        wk_b = layer.get_buffer("wk_b")  # [NH, qk_nope, kv_lora] bf16
        wv_b = layer.get_buffer("wv_b")  # [NH, v_head, kv_lora] bf16

        q_abs = bf16_einsum_f32("thn,hnl->thl", q_nope, wk_b)
        scale = 1.0 / math.sqrt(float(cfg.qk_head))
        scores = (
            bf16_einsum_f32("thl,sl->ths", q_abs, c_all)
            + bf16_einsum_f32("thr,sr->ths", q_rope, kr_all)
        ) * scale
        scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))

        # Sink softmax using learnable_sink_param [NH]
        sinks = layer.get_buffer("sinks").reshape(1, NH, 1).expand(T, NH, 1)
        probs = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
        ctx_lat = bf16_einsum_f32("ths,sl->thl", probs, c_all)
        attn_out = bf16_einsum_f32("thl,hvl->thv", ctx_lat, wv_b).reshape(T, NH * cfg.v_head)

        gate = m["linear_gate"](cur)
        attn_out = attn_out * torch.sigmoid(gate[:, : NH * cfg.v_head])
        o = m["o_proj"](attn_out)
        return _rms_norm(o, layer.get_buffer("post_proj_norm"), cfg.rms_eps)

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Hy4Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids_list = [int(t) for t in token_ids]
        ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
        T = len(ids_list)
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg

        from siphon.kernels import (
            hy4_attn_post_fast,
            hy4_attn_pre_fast,
            hy4_moe_post_fast,
            hy4_router_shared_fast,
            is_fast_mode,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        emb = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        x = emb.unsqueeze(1).expand(T, cfg.hc, cfg.hidden_size).clone()
        record_layer("embed", x)

        for il, layer in enumerate(self.layers):
            if layer.engram_mod >= 0:
                x = self._apply_engram(layer, x, ids_list, cache.engram_ctx, vlen)

            if use_fast:
                post_a, q_abs, q_rope, kv_row, gate = hy4_attn_pre_fast(x, layer, positions, cfg)
                kv_cache = cache.mla_kv[il]
                cap = kv_cache.shape[0]
                if layer.is_swa:
                    kv_cache[positions % cap] = kv_row.to(kv_cache.dtype)
                    slot_ids = cache.slot_ids_swa
                else:
                    kv_cache[positions] = kv_row.to(kv_cache.dtype)
                    slot_ids = cache.slot_ids_full
                x = hy4_attn_post_fast(x, post_a, q_abs, q_rope, gate, kv_cache, positions, slot_ids, layer, cfg)
            else:
                cur_a, post_a = self._hc_pre(
                    x, layer.get_buffer("hc_a_fn"), layer.get_buffer("hc_a_sc"), layer.get_buffer("hc_a_base")
                )
                cur_an = _rms_norm(cur_a, layer.get_buffer("in_ln"), cfg.rms_eps)
                sub_a = self._run_attn(layer, il, cur_an, cache, pos_start)
                x = x + sub_a.unsqueeze(1) * post_a.unsqueeze(-1)

            if not layer.is_moe:
                cur_m, post_m = self._hc_pre(
                    x, layer.get_buffer("hc_m_fn"), layer.get_buffer("hc_m_sc"), layer.get_buffer("hc_m_base")
                )
                cur_mn = _rms_norm(cur_m, layer.get_buffer("post_ln"), cfg.rms_eps)
                g = layer.mods["dense_gate"](cur_mn)
                u = layer.mods["dense_up"](cur_mn)
                d = layer.mods["dense_down"](F.silu(g) * u)
                sub_m = _rms_norm(d, layer.get_buffer("post_fc2_norm"), cfg.rms_eps)
                x = x + sub_m.unsqueeze(1) * post_m.unsqueeze(-1)
            else:
                if use_fast:
                    post_m, top_idx, top_w, z, sh_out = hy4_router_shared_fast(x, layer, cfg)
                else:
                    cur_m, post_m = self._hc_pre(
                        x, layer.get_buffer("hc_m_fn"), layer.get_buffer("hc_m_sc"), layer.get_buffer("hc_m_base")
                    )
                    cur_mn = _rms_norm(cur_m, layer.get_buffer("post_ln"), cfg.rms_eps)
                    r_logits = bf16_matmul_f32(cur_mn, layer.get_buffer("gate_w").t())
                    pr = torch.sigmoid(r_logits)
                    sel = pr + layer.get_buffer("gate_bias").unsqueeze(0)
                    _, top_idx = torch.topk(sel, cfg.top_k, dim=-1)
                    top_p = torch.gather(pr, -1, top_idx)
                    top_w = top_p * (cfg.routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
                    z = layer.mods["routed_down"](cur_mn)  # [T, 1536]

                moe_idx = il - 1
                layer_base = moe_idx * cfg.n_experts
                top_idx_np = top_idx[:vlen].cpu().numpy()
                z_parts = []
                step_t = max(1, min(vlen, max(1, self.expert_pool.hbm_slots // cfg.top_k)))
                for t0 in range(0, vlen, step_t):
                    t1 = min(vlen, t0 + step_t)
                    flat_gids = [layer_base + int(e) for e in top_idx_np[t0:t1].reshape(-1)]
                    flat_slots = self.expert_pool.ensure_resident_batch(flat_gids)
                    slot_mat = [flat_slots[r * cfg.top_k : (r + 1) * cfg.top_k] for r in range(t1 - t0)]
                    z_parts.append(
                        eval_int4_g64_moe_chunk(
                            self.expert_pool.hbm_pool,
                            z[t0:t1],
                            slot_mat,
                            top_w[t0:t1],
                            self.expert_layout,
                            chunk_k=cfg.top_k,
                            swiglu_limit=cfg.swiglu_limit,
                        )
                    )
                z_out = z_parts[0] if len(z_parts) == 1 else torch.cat(z_parts, dim=0)
                if vlen < T:
                    pad_z = torch.zeros((T - vlen, cfg.latent_dim), dtype=z_out.dtype, device=self.device)
                    z_out = torch.cat([z_out, pad_z], dim=0)

                if use_fast:
                    x = hy4_moe_post_fast(x, post_m, z_out, sh_out, layer, cfg)
                else:
                    routed = layer.mods["routed_up"](z_out)
                    sh_g = layer.mods["sh_gate"](cur_mn)
                    sh_u = layer.mods["sh_up"](cur_mn)
                    sh_out = layer.mods["sh_down"](F.silu(sh_g) * sh_u)
                    sub_m = _rms_norm(routed + sh_out, layer.get_buffer("combine_norm"), cfg.rms_eps)
                    x = x + sub_m.unsqueeze(1) * post_m.unsqueeze(-1)
            record_layer(f"layer.{il:02d}", x)

        hist = [cache.engram_ctx[0], cache.engram_ctx[1]] + ids_list[:vlen]
        cache.engram_ctx = (hist[-2], hist[-1])
        cache.seq_len += vlen

        x_sel = x[vlen - 1 : vlen] if return_last_only else x[:vlen]
        T_sel = x_sel.shape[0]
        fl = _rms_norm(x_sel.reshape(T_sel, cfg.hc * cfg.hidden_size), None, cfg.rms_eps)
        mix = bf16_matmul_f32(fl, self.hc_head_fn.t())
        pre = torch.sigmoid(mix * self.hc_head_scale[0] + self.hc_head_base.unsqueeze(0)) + cfg.hc_eps
        hh = (pre.unsqueeze(-1) * x_sel).sum(dim=1)
        hf = _rms_norm(hh, self.final_norm, cfg.rms_eps)
        if use_fast and self.lm_head_cm is not None:
            from siphon.kernels import pallas_int8_colmajor_gemv_fast

            if int(hf.shape[0]) == 1:
                pal = pallas_int8_colmajor_gemv_fast(hf, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                if pal is not None:
                    return pal
            return bf16_matmul_f32(hf, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        return self.lm_head(hf)

    @classmethod
    def from_container(
        cls,
        container_path: str | Path,
        engram_path: Optional[str | Path] = None,
        *,
        hbm_expert_gb: float = 6.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Hy4FlashModel":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        container_path = Path(container_path)
        reader = SkContainerReader(container_path)
        cfg = Hy4Config.from_manifest(reader.manifest)

        if engram_path is None:
            cands = [
                p for p in container_path.parent.glob("*Engram*")
                if p.is_file() and SkContainerReader.is_container(p)
            ]
            engram_path = cands[0] if cands else None
        else:
            engram_path = Path(engram_path)

        from siphon.kernels import is_fast_mode

        L = cfg.latent_dim
        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(2 * L, L, L, L)
        layout = pair_int4_g64_layout(2 * L, L, L, L, with_inv_sxd=True, colmajor=use_cm)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        n_moe = cfg.n_layers - 1
        total_experts = n_moe * cfg.n_experts
        hbm_slots = max(cfg.top_k * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Hy4-Flash from {container_path} on {dev} "
            f"(L={cfg.n_layers}, MoE={n_moe}x{cfg.n_experts}, INT4-g64 slot={slot_bytes/1e6:.2f} MB, "
            f"HBM pool={min(hbm_slots, total_experts)} / {total_experts}, engram={engram_path})",
            flush=True,
        )

        def load_lin(name: str) -> Int8Lin:
            q_np, s_np = reader.get_trunk_int8(name)
            return Int8Lin(
                torch.from_numpy(q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s_np).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_trunk_f32(name)).to(device=dev, dtype=torch.float32)

        emb_q_np, emb_s_np = reader.get_trunk_int8("model.embed_tokens.weight")
        embed_q = torch.from_numpy(emb_q_np).to(device=dev, dtype=torch.int8)
        embed_scale = torch.from_numpy(emb_s_np).to(device=dev, dtype=torch.float32)
        from siphon.kernels import is_fast_mode, pallas_int8_colmajor_pad_out

        lm_q_np, lm_s_np = reader.get_trunk_int8("lm_head.weight")
        lm_head_cm = None
        if is_fast_mode() and dev.type == "tpu" and (cfg.hidden_size % 128 == 0):
            o_pad = pallas_int8_colmajor_pad_out(cfg.vocab_size)
            cm_np = np.zeros((cfg.hidden_size, o_pad), dtype=np.int8)
            cm_np[:, : cfg.vocab_size] = lm_q_np.T
            lm_head_cm = torch.from_numpy(cm_np).to(device=dev, dtype=torch.int8)
            del cm_np
            lm_head = Int8Lin(
                torch.empty((0, cfg.hidden_size), dtype=torch.int8, device=dev),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np
        else:
            lm_head = Int8Lin(
                torch.from_numpy(lm_q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np
        hc_head_fn = load_f32("model.hc_head.hc_head_fn").reshape(cfg.hc, cfg.hc * cfg.hidden_size)
        hc_head_scale = load_f32("model.hc_head.hc_head_scale").reshape(-1)
        hc_head_base = load_f32("model.hc_head.hc_head_base").reshape(-1)
        final_norm = load_f32("model.norm.weight").reshape(-1)

        engram_map = {lid: idx for idx, lid in enumerate(cfg.engram_layers)}
        layers: List[Hy4Layer] = []
        for il in range(cfg.n_layers):
            p = f"model.layers.{il}"
            pa = f"{p}.self_attn"
            pm = f"{p}.mlp"
            NH = cfg.heads_swa if cfg.is_swa[il] else cfg.heads_sparse
            mods = nn.ModuleDict()
            bufs: Dict[str, torch.Tensor] = {}

            bufs["hc_a_fn"] = load_f32(f"{p}.hc_attn_layer.hc_pre.hc_fn").reshape(2 * cfg.hc, cfg.hc * cfg.hidden_size)
            bufs["hc_a_sc"] = load_f32(f"{p}.hc_attn_layer.hc_pre.hc_scale").reshape(-1)
            bufs["hc_a_base"] = load_f32(f"{p}.hc_attn_layer.hc_pre.hc_base").reshape(-1)
            bufs["hc_m_fn"] = load_f32(f"{p}.hc_mlp_layer.hc_pre.hc_fn").reshape(2 * cfg.hc, cfg.hc * cfg.hidden_size)
            bufs["hc_m_sc"] = load_f32(f"{p}.hc_mlp_layer.hc_pre.hc_scale").reshape(-1)
            bufs["hc_m_base"] = load_f32(f"{p}.hc_mlp_layer.hc_pre.hc_base").reshape(-1)
            bufs["in_ln"] = load_f32(f"{p}.input_layernorm.weight").reshape(-1)
            bufs["post_ln"] = load_f32(f"{p}.post_attention_layernorm.weight").reshape(-1)

            mods["q_a_proj"] = load_lin(f"{pa}.q_a_proj.weight")
            bufs["q_a_ln"] = load_f32(f"{pa}.q_a_layernorm.weight").reshape(-1)
            mods["q_b_proj"] = load_lin(f"{pa}.q_b_proj.weight")
            mods["kv_a_proj"] = load_lin(f"{pa}.kv_a_proj_with_mqa.weight")
            bufs["kv_a_ln"] = load_f32(f"{pa}.kv_a_layernorm.weight").reshape(-1)
            kv_b = reader.get_trunk_f32(f"{pa}.kv_b_proj.weight").reshape(NH, cfg.qk_nope + cfg.v_head, cfg.kv_lora)
            bufs["wk_b"] = torch.from_numpy(np.ascontiguousarray(kv_b[:, : cfg.qk_nope, :])).to(dev, torch.bfloat16)
            bufs["wv_b"] = torch.from_numpy(np.ascontiguousarray(kv_b[:, cfg.qk_nope :, :])).to(dev, torch.bfloat16)
            bufs["sinks"] = load_f32(f"{pa}.learnable_sink_param").reshape(-1)
            mods["linear_gate"] = load_lin(f"{pa}.linear_gate.weight")
            mods["o_proj"] = load_lin(f"{pa}.o_proj.weight")
            bufs["post_proj_norm"] = load_f32(f"{pa}.post_proj_norm.weight").reshape(-1)

            emod = engram_map.get(il, -1)
            if emod >= 0:
                pe = f"{p}.engram_layer"
                lnw = np.concatenate(
                    [reader.get_trunk_f32(f"{pe}.lookup_per_head_norms.{ch}.weight").reshape(96) for ch in range(16)]
                )
                bufs["eng_lnw"] = torch.from_numpy(lnw).to(dev, torch.float32)
                mods["eng_v"] = load_lin(f"{pe}.value_proj.weight")
                bufs["eng_vb"] = load_f32(f"{pe}.value_proj.bias").reshape(-1)
                bufs["eng_pre_gamma"] = load_f32(f"{pe}.unified_pre_gamma").reshape(-1)
                for j in range(cfg.hc):
                    mods[f"eng_k{j}"] = load_lin(f"{pe}.key_projs.{j}.weight")
                    bufs[f"eng_kb{j}"] = load_f32(f"{pe}.key_projs.{j}.bias").reshape(-1)
                    bufs[f"eng_nk{j}"] = load_f32(f"{pe}.norm_key.{j}.weight").reshape(-1)
                    bufs[f"eng_nq{j}"] = load_f32(f"{pe}.norm_query.{j}.weight").reshape(-1)
                    bufs[f"eng_hs{j}"] = load_f32(f"{pe}.unified_per_hc_scales.{j}").reshape(-1)

            if il == 0:
                mods["dense_gate"] = load_lin(f"{pm}.gate_proj.weight")
                mods["dense_up"] = load_lin(f"{pm}.up_proj.weight")
                mods["dense_down"] = load_lin(f"{pm}.down_proj.weight")
                bufs["post_fc2_norm"] = load_f32(f"{pm}.post_fc2_norm.weight").reshape(-1)
            else:
                bufs["gate_w"] = load_f32(f"{pm}.gate.weight").reshape(cfg.n_experts, cfg.hidden_size)
                bufs["gate_bias"] = load_f32(f"{pm}.gate.e_score_correction_bias").reshape(-1)
                mods["routed_down"] = load_lin(f"{pm}.routed_expert_down_proj.weight")
                mods["routed_up"] = load_lin(f"{pm}.routed_expert_up_proj.weight")
                mods["sh_gate"] = load_lin(f"{pm}.shared_experts.gate_proj.weight")
                mods["sh_up"] = load_lin(f"{pm}.shared_experts.up_proj.weight")
                mods["sh_down"] = load_lin(f"{pm}.shared_experts.down_proj.weight")
                bufs["combine_norm"] = load_f32(f"{pm}.combine_output_norm.weight").reshape(-1)

            layers.append(Hy4Layer(cfg.is_swa[il], il > 0, emod, mods, bufs))
            if (il + 1) % 10 == 0 or il == cfg.n_layers - 1:
                print(f"[siphon/torch]   loaded Hy4-Flash trunk layer {il+1}/{cfg.n_layers}", flush=True)

        dir_lookup: Dict[int, int] = {}
        for moe_i in range(n_moe):
            for r_idx in range(cfg.n_experts):
                d_idx = moe_i * cfg.n_experts + r_idx
                eid = int(reader.experts[d_idx].expert_id)
                dir_lookup[moe_i * cfg.n_experts + eid] = d_idx

        def _load_hy4_expert(gid: int) -> np.ndarray:
            d_idx = dir_lookup[gid]
            ent, body = reader.read_expert_body(d_idx)
            raw_u8 = np.frombuffer(body, dtype=np.uint8)
            sq = np.frombuffer(body[: 2 * L], dtype=np.float16).astype(np.float32)
            inv_sq = (1.0 / np.where(np.abs(sq) > 1e-12, sq, 1.0)).astype(np.float32)
            gu_p, gu_s = dequant_sk_to_int4_g64(raw_u8[2 * L : ent.dn_offset], ent.gu_code_id, 2 * L, L, False)
            dn_p, dn_s = dequant_sk_to_int4_g64(raw_u8[ent.dn_offset :], ent.dn_code_id, L, L, False)
            return pack_pair_int4_g64_prequant(gu_p, gu_s, dn_p, dn_s, layout, inv_sxd=inv_sq)

        pool = TpuSyncExpertPool(
            num_layers=n_moe,
            num_experts_per_layer=cfg.n_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"hy4_{'cm_' if use_cm else ''}{container_path.stem[:20]}",
            on_demand_loader=_load_hy4_expert,
            ssd_loader_workers=8,
            device=dev,
        )

        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 256))))
        # Keep reader open for on-demand Tier-3 S_K container SSD expert reads
        engram_table = Hy4EngramTable(engram_path, cfg)
        sync_device(dev)
        print(
            f"[siphon/torch] Hy4-Flash ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            hc_head_fn=hc_head_fn,
            hc_head_scale=hc_head_scale,
            hc_head_base=hc_head_base,
            final_norm=final_norm,
            lm_head=lm_head,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            engram_table=engram_table,
            lm_head_cm=lm_head_cm,
            device=dev,
        )
