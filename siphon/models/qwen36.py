"""Qwen3.6-35B-A3B & Ornith-1.5-35B-A3B (qwen35moe) in PyTorch + TorchTPU + tpu-sync.

Exact implementation matching llama.cpp `qwen35moe`:
  - 40 layers: 30 Gated DeltaNet (l % 4 != 3) + 10 Full Attention (l % 4 == 3)
  - GDN: conv1d(K=4) + SiLU + L2-norm Q/K + MODULO head pairing (kh = h % HK),
    exact delta-rule state recurrence + `1/sqrt(128)` scaling + RMSNorm * silu(z)
  - Full Attention: attn_q -> [n_head, 2, 256] (query | sigmoid gate), Q/K RMSNorm,
    partial NeoX RoPE (64 dims, theta=1e7), GQA 16/2
  - 256 INT4-g64 routed experts/layer (top-8 softmax normalized) streamed across
    TPU HBM <-> tpu-sync Host DRAM + sigmoid-gated shared expert
  - Loads directly from GGUF (MXFP4_MOE / UD-Q4_K_XL / Q4_K_M / etc.) via 24-core OpenMP!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siphon.gguf_io import GgufModelReader
from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    can_use_colmajor_pair,
    eval_int4_g64_moe_chunk,
    int8_linear,
    pack_int4_g64_colmajor_matrix,
    pair_int4_g64_layout,
)
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


@dataclass
class Qwen36Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    vocab_size: int = 248320
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    n_rot: int = 64
    rope_theta: float = 10000000.0
    full_attention_interval: int = 4
    ssm_conv_kernel: int = 4
    ssm_state_size: int = 128
    ssm_k_heads: int = 16
    ssm_v_heads: int = 32
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    eos_token_id: int = 248044

    def is_full(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attention_interval == 0

    @classmethod
    def from_gguf(cls, reader: GgufModelReader) -> "Qwen36Config":
        m = reader.meta
        arch = reader.arch or "qwen35moe"
        def g(key: str, default):
            return m.get(f"{arch}.{key}", m.get(key, default))

        n_embd = int(g("embedding_length", 2048))
        n_layers = int(g("block_count", 40)) - int(g("nextn_predict_layers", 0))
        n_head = int(g("attention.head_count", 16))
        n_kv = int(g("attention.head_count_kv", 2))
        hd = int(g("attention.key_length", 256))
        n_rot = int(g("rope.dimension_count", 64))
        rope_theta = float(g("rope.freq_base", 10000000.0))
        iv = int(g("full_attention_interval", 4))
        # Exclude trailing MTP/NextN predictor blocks whose mixer type mismatches the periodic pattern
        while n_layers > 0:
            il = n_layers - 1
            expect_full = ((il + 1) % iv == 0)
            req_t = f"blk.{il}.attn_q.weight" if expect_full else f"blk.{il}.attn_qkv.weight"
            if reader.has_tensor(req_t):
                break
            n_layers -= 1
        conv_k = int(g("ssm.conv_kernel", 4))
        ssm_s = int(g("ssm.state_size", 128))
        ssm_hk = int(g("ssm.group_count", 16))
        ssm_hv = int(g("ssm.time_step_rank", 32))
        n_exp = int(g("expert_count", 256))
        top_k = int(g("expert_used_count", 8))
        moe_i = int(g("expert_feed_forward_length", 512))
        sh_i = int(g("expert_shared_feed_forward_length", 512))
        eps = float(g("attention.layer_norm_rms_epsilon", 1e-6))
        vocab = int(reader.tensors["token_embd.weight"].dims[1])
        eos = int(m.get("tokenizer.ggml.eos_token_id", 248044))
        return cls(
            hidden_size=n_embd,
            num_hidden_layers=n_layers,
            vocab_size=vocab,
            num_attention_heads=n_head,
            num_key_value_heads=n_kv,
            head_dim=hd,
            n_rot=n_rot,
            rope_theta=rope_theta,
            full_attention_interval=iv,
            ssm_conv_kernel=conv_k,
            ssm_state_size=ssm_s,
            ssm_k_heads=ssm_hk,
            ssm_v_heads=ssm_hv,
            num_experts=n_exp,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_i,
            shared_expert_intermediate_size=sh_i,
            rms_norm_eps=eps,
            eos_token_id=eos,
        )


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)


def _apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, n_rot: int, rope_theta: float) -> torch.Tensor:
    half = n_rot // 2
    idx = torch.arange(0, n_rot, 2, dtype=torch.float32, device=x.device)
    freqs = 1.0 / (rope_theta ** (idx / float(n_rot)))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    x_rot = x[..., :n_rot]
    x_pass = x[..., n_rot:]
    a, b = x_rot[..., :half], x_rot[..., half:]
    return torch.cat([torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1), x_pass], dim=-1)


class _Int8Linear(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class Qwen36LayerTrunk(nn.Module):
    def __init__(
        self,
        is_full: bool,
        attn_norm: torch.Tensor,
        post_attn_norm: torch.Tensor,
        mixer: Dict[str, object],
        router_w: torch.Tensor,
        sh_gate: _Int8Linear,
        sh_up: _Int8Linear,
        sh_down: _Int8Linear,
        sh_gate_w: torch.Tensor,
    ):
        super().__init__()
        self.is_full = is_full
        self.register_buffer("attn_norm", attn_norm, persistent=False)
        self.register_buffer("post_attn_norm", post_attn_norm, persistent=False)
        if is_full:
            self.q_proj: _Int8Linear = mixer["q_proj"]
            self.k_proj: _Int8Linear = mixer["k_proj"]
            self.v_proj: _Int8Linear = mixer["v_proj"]
            self.o_proj: _Int8Linear = mixer["o_proj"]
            self.register_buffer("q_norm", mixer["q_norm"], persistent=False)
            self.register_buffer("k_norm", mixer["k_norm"], persistent=False)
        else:
            self.in_proj_qkv: _Int8Linear = mixer["in_proj_qkv"]
            self.in_proj_z: _Int8Linear = mixer["in_proj_z"]
            self.out_proj: _Int8Linear = mixer["out_proj"]
            self.register_buffer("w_alpha", mixer["w_alpha"], persistent=False)
            self.register_buffer("w_beta", mixer["w_beta"], persistent=False)
            self.register_buffer("conv1d", mixer["conv1d"], persistent=False)
            self.register_buffer("ssm_a", mixer["ssm_a"], persistent=False)
            self.register_buffer("dt_bias", mixer["dt_bias"], persistent=False)
            self.register_buffer("ssm_norm", mixer["ssm_norm"], persistent=False)

        self.register_buffer("router_w", router_w, persistent=False)
        self.sh_gate = sh_gate
        self.sh_up = sh_up
        self.sh_down = sh_down
        self.register_buffer("sh_gate_w", sh_gate_w, persistent=False)


@dataclass
class Qwen36Cache:
    max_ctx: int
    gdn_state: Dict[int, torch.Tensor]
    gdn_conv: Dict[int, torch.Tensor]
    kv_k: Dict[int, torch.Tensor]
    kv_v: Dict[int, torch.Tensor]
    slot_ids: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: Qwen36Config, max_ctx: int = 4096, device: Optional[torch.device] = None) -> "Qwen36Cache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        conv_dim = 2 * cfg.ssm_k_heads * cfg.ssm_state_size + cfg.ssm_v_heads * cfg.ssm_state_size
        gdn_state, gdn_conv, kv_k, kv_v = {}, {}, {}, {}
        for il in range(cfg.num_hidden_layers):
            if cfg.is_full(il):
                kv_k[il] = torch.zeros((max_ctx, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev)
                kv_v[il] = torch.zeros((max_ctx, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev)
            else:
                gdn_state[il] = torch.zeros((cfg.ssm_v_heads, cfg.ssm_state_size, cfg.ssm_state_size), dtype=torch.float32, device=dev)
                gdn_conv[il] = torch.zeros((cfg.ssm_conv_kernel - 1, conv_dim), dtype=torch.float32, device=dev)
        return cls(
            max_ctx=max_ctx,
            gdn_state=gdn_state,
            gdn_conv=gdn_conv,
            kv_k=kv_k,
            kv_v=kv_v,
            slot_ids=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


class Qwen36Model(nn.Module):
    """Qwen3.6-35B-A3B & Ornith-1.5-35B-A3B (`qwen35moe`) on TorchTPU + tpu-sync."""

    def __init__(
        self,
        cfg: Qwen36Config,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        output_norm: torch.Tensor,
        lm_head: Optional[_Int8Linear],
        layers: List[Qwen36LayerTrunk],
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        lm_head_cm: Optional[torch.Tensor] = None,
        lm_head_i4_p_cm: Optional[torch.Tensor] = None,
        lm_head_i4_s_cm: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else output_norm.device
        self.embed_on_cpu = embed_q.device.type == "cpu" and self.device.type != "cpu"
        if self.embed_on_cpu:
            # Keep 0.47 GiB INT8 embedding table on host CPU to free TPU HBM for pinned expert layers
            self._embed_q_cpu = embed_q
            self._embed_scale_cpu = embed_scale
            self.embed_q = None
            self.embed_scale = None
        else:
            self._embed_q_cpu = None
            self._embed_scale_cpu = None
            self.register_buffer("embed_q", embed_q, persistent=False)
            self.register_buffer("embed_scale", embed_scale, persistent=False)
        self.register_buffer("output_norm", output_norm, persistent=False)
        self.lm_head = lm_head
        if lm_head_cm is not None:
            self.register_buffer("lm_head_cm", lm_head_cm, persistent=False)
        else:
            self.lm_head_cm = None
        if lm_head_i4_p_cm is not None and lm_head_i4_s_cm is not None:
            self.register_buffer("lm_head_i4_p_cm", lm_head_i4_p_cm, persistent=False)
            self.register_buffer("lm_head_i4_s_cm", lm_head_i4_s_cm, persistent=False)
        else:
            self.lm_head_i4_p_cm = None
            self.lm_head_i4_s_cm = None
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        n_pin = expert_pool.pinned_slots // cfg.num_experts if cfg.num_experts > 0 else 0
        self._pinned_base_t: Dict[int, torch.Tensor] = {
            il: torch.tensor([il * cfg.num_experts], dtype=torch.int32, device=self.device)
            for il in range(n_pin)
        }

    def create_cache(self, max_ctx: int = 4096) -> Qwen36Cache:
        return Qwen36Cache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _run_gdn(
        self, layer: Qwen36LayerTrunk, il: int, h: torch.Tensor, cache: Qwen36Cache, valid_len: Optional[int] = None
    ) -> torch.Tensor:
        cfg = self.cfg
        T = h.shape[0]
        vlen = T if valid_len is None else int(valid_len)
        hk, hv, S = cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_state_size
        qk_dim, v_dim = hk * S, hv * S
        gdn_rep = hv // hk
        eps = cfg.rms_norm_eps

        qkv = layer.in_proj_qkv(h)
        z = layer.in_proj_z(h)
        a = bf16_matmul_f32(h, layer.w_alpha.t())
        b = bf16_matmul_f32(h, layer.w_beta.t())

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

        # IMPORTANT: qwen35moe uses MODULO head pairing (kh = h % HK), matching q36ref.cu!
        q_exp = q.repeat(1, gdn_rep, 1)  # [T, hv, S]
        k_exp = k.repeat(1, gdn_rep, 1)

        v_a = a + layer.dt_bias.to(torch.float32).unsqueeze(0)
        sp = torch.where(v_a > 20.0, v_a, torch.log1p(torch.exp(torch.clamp(v_a, max=20.0))))
        log_g = sp * layer.ssm_a.to(torch.float32).unsqueeze(0)
        beta = torch.sigmoid(b)

        inv_sqrt_s = 1.0 / math.sqrt(S)
        st = cache.gdn_state[il]  # [hv, S_v, S_k] -> matching q36ref: S[h, i, j] * k[j]
        from siphon.kernels import gdn_recurrence_fast, is_fast_mode

        if is_fast_mode() and self.device.type == "tpu":
            oc, st = gdn_recurrence_fast(q_exp, k_exp, v, log_g, beta, st, inv_sqrt_s, valid_len=vlen)
            cache.gdn_state[il] = st
        else:
            g = torch.exp(log_g)
            outs = []
            for t in range(T):
                qt, kt, vt, gt, bt = q_exp[t], k_exp[t], v[t], g[t], beta[t]
                sk = (st * kt.unsqueeze(1)).sum(dim=-1)
                delta = (vt - gt.unsqueeze(-1) * sk) * bt.unsqueeze(-1)
                st = gt[:, None, None] * st + delta.unsqueeze(-1) * kt.unsqueeze(1)
                ot = (st * qt.unsqueeze(1)).sum(dim=-1) * inv_sqrt_s
                outs.append(ot)
            cache.gdn_state[il] = st
            oc = torch.stack(outs, dim=0)

        # qwen35moe uses SiLU(z) gated RMSNorm (NOT sigmoid(z) like Qwen4!)
        oc_norm = _rms_norm(oc, layer.ssm_norm.reshape(1, 1, S), eps) * F.silu(z.reshape(T, hv, S))
        return layer.out_proj(oc_norm.reshape(T, v_dim))

    def _run_full_attn(self, layer: Qwen36LayerTrunk, il: int, h: torch.Tensor, cache: Qwen36Cache, pos_start: int) -> torch.Tensor:
        cfg = self.cfg
        T = h.shape[0]
        n_head, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = n_head // n_kv
        eps = cfg.rms_norm_eps

        qg = layer.q_proj(h).reshape(T, n_head, 2, hd)
        q_raw, gate_a = qg[:, :, 0, :], qg[:, :, 1, :]
        k_raw = layer.k_proj(h).reshape(T, n_kv, hd)
        v_raw = layer.v_proj(h).reshape(T, n_kv, hd)

        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)
        q = _apply_partial_rope(_rms_norm(q_raw, layer.q_norm.reshape(1, 1, hd), eps), positions, cfg.n_rot, cfg.rope_theta)
        k = _apply_partial_rope(_rms_norm(k_raw, layer.k_norm.reshape(1, 1, hd), eps), positions, cfg.n_rot, cfg.rope_theta)

        cache.kv_k[il][positions] = k.to(cache.kv_k[il].dtype)
        cache.kv_v[il][positions] = v_raw.to(cache.kv_v[il].dtype)

        from siphon.kernels import is_fast_mode, sdpa_gqa_cached_fast

        if is_fast_mode() and self.device.type == "tpu":
            attn_out = sdpa_gqa_cached_fast(
                q, cache.kv_k[il], cache.kv_v[il], positions, cache.slot_ids, is_swa=False, scale=1.0 / math.sqrt(hd)
            ).reshape(T, n_head, hd)
        else:
            cap = cache.kv_k[il].shape[0]
            causal = cache.slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
            q_g = q.reshape(T, n_kv, n_rep, hd)
            scores = bf16_einsum_f32("tgrd,sgd->tgrs", q_g, cache.kv_k[il]).reshape(T, n_head, cap) / math.sqrt(hd)
            scores = torch.where(causal.unsqueeze(1), scores, torch.full_like(scores, -1e30))
            probs = torch.softmax(scores, dim=-1)
            attn_out = bf16_einsum_f32(
                "tgrs,sgd->tgrd",
                probs.reshape(T, n_kv, n_rep, cap),
                cache.kv_v[il],
            ).reshape(T, n_head, hd)
        attn_out = (attn_out * torch.sigmoid(gate_a)).reshape(T, n_head * hd)
        return layer.o_proj(attn_out)

    def _eval_moe_tokens(self, h2: torch.Tensor, slot_mat: List[List[int]], top_w: torch.Tensor) -> torch.Tensor:
        return eval_int4_g64_moe_chunk(
            self.expert_pool.hbm_pool,
            h2,
            slot_mat,
            top_w,
            self.expert_layout,
            chunk_k=self.cfg.num_experts_per_tok,
        )

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Qwen36Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        id_list = [int(t) for t in token_ids]
        T = len(id_list)
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg

        if self.embed_on_cpu:
            ids_cpu = torch.tensor(id_list, dtype=torch.long)
            x_cpu = self._embed_q_cpu[ids_cpu].to(torch.float32) * self._embed_scale_cpu[ids_cpu].unsqueeze(-1)
            x = x_cpu.to(device=self.device, dtype=torch.float32)
        else:
            ids = torch.tensor(id_list, dtype=torch.long, device=self.device)
            x = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        record_layer("embed", x)

        from siphon.kernels import (
            eval_int4_g64_colmajor_decode_and_add_pallas,
            is_fast_mode,
            pallas_int4_g64_colmajor_linear_fast,
            pallas_int8_colmajor_gemv_fast,
            qwen36_full_attn_out_fast,
            qwen36_full_attn_qkv_rope_fast,
            qwen36_full_post_pinned_decode_fast,
            qwen36_full_post_to_router_fast,
            qwen36_gdn_block_fast,
            qwen36_gdn_pinned_decode_fast,
            qwen36_gdn_to_router_fast,
            qwen36_router_shared_fast,
            sdpa_gqa_cached_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        use_cm_add = use_fast and bool(self.expert_layout.get("colmajor", False))
        positions = (
            torch.tensor([pos_start], dtype=torch.long, device=self.device)
            if T == 1
            else (pos_start + torch.arange(T, dtype=torch.long, device=self.device))
        )
        for il in range(cfg.num_hidden_layers):
            layer: Qwen36LayerTrunk = self.layers[il]
            base_off_t = self._pinned_base_t.get(il) if (T == 1 and use_cm_add) else None
            if base_off_t is not None and not layer.is_full:
                pin_out = qwen36_gdn_pinned_decode_fast(
                    x, layer, cache.gdn_conv[il], cache.gdn_state[il],
                    self.expert_pool.hbm_pool, base_off_t, self.expert_layout,
                    hk=cfg.ssm_k_heads, hv=cfg.ssm_v_heads, S=cfg.ssm_state_size,
                    top_k=cfg.num_experts_per_tok, eps=cfg.rms_norm_eps,
                )
                if pin_out is not None:
                    x, cache.gdn_conv[il], cache.gdn_state[il] = pin_out
                    self.expert_pool.telemetry.total_lookups += cfg.num_experts_per_tok
                    self.expert_pool.telemetry.hbm_hits += cfg.num_experts_per_tok
                    record_layer(f"layer.{il:02d}", x)
                    continue
            if base_off_t is not None and layer.is_full:
                q, k, v_raw, gate_a = qwen36_full_attn_qkv_rope_fast(
                    x, layer, positions,
                    n_head=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                    hd=cfg.head_dim, n_rot=cfg.n_rot, theta=cfg.rope_theta, eps=cfg.rms_norm_eps,
                )
                cache.kv_k[il][positions] = k.to(cache.kv_k[il].dtype)
                cache.kv_v[il][positions] = v_raw.to(cache.kv_v[il].dtype)
                pin_x = qwen36_full_post_pinned_decode_fast(
                    x, q, gate_a, cache.kv_k[il], cache.kv_v[il], positions, cache.slot_ids,
                    layer, self.expert_pool.hbm_pool, base_off_t, self.expert_layout,
                    n_head=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                    hd=cfg.head_dim, top_k=cfg.num_experts_per_tok, eps=cfg.rms_norm_eps,
                )
                if pin_x is not None:
                    x = pin_x
                    self.expert_pool.telemetry.total_lookups += cfg.num_experts_per_tok
                    self.expert_pool.telemetry.hbm_hits += cfg.num_experts_per_tok
                    record_layer(f"layer.{il:02d}", x)
                    continue

            if use_fast and not layer.is_full and T <= 64:
                x, cache.gdn_conv[il], cache.gdn_state[il], h2, top_w, top_idx, sh_out = qwen36_gdn_to_router_fast(
                    x, layer, cache.gdn_conv[il], cache.gdn_state[il],
                    hk=cfg.ssm_k_heads, hv=cfg.ssm_v_heads, S=cfg.ssm_state_size,
                    top_k=cfg.num_experts_per_tok, eps=cfg.rms_norm_eps, valid_len=vlen,
                )
            elif use_fast and layer.is_full:
                q, k, v_raw, gate_a = qwen36_full_attn_qkv_rope_fast(
                    x, layer, positions,
                    n_head=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                    hd=cfg.head_dim, n_rot=cfg.n_rot, theta=cfg.rope_theta, eps=cfg.rms_norm_eps,
                )
                cache.kv_k[il][positions] = k.to(cache.kv_k[il].dtype)
                cache.kv_v[il][positions] = v_raw.to(cache.kv_v[il].dtype)
                x, h2, top_w, top_idx, sh_out = qwen36_full_post_to_router_fast(
                    x, q, gate_a, cache.kv_k[il], cache.kv_v[il], positions, cache.slot_ids,
                    layer, n_head=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                    hd=cfg.head_dim, top_k=cfg.num_experts_per_tok, eps=cfg.rms_norm_eps,
                )
            else:
                h = _rms_norm(x, layer.attn_norm, cfg.rms_norm_eps)
                if layer.is_full:
                    y = self._run_full_attn(layer, il, h, cache, pos_start)
                else:
                    y = self._run_gdn(layer, il, h, cache, valid_len=vlen)
                x = x + y
                if use_fast:
                    h2, top_w, top_idx, sh_out = qwen36_router_shared_fast(
                        x, layer, top_k=cfg.num_experts_per_tok, eps=cfg.rms_norm_eps
                    )
                else:
                    h2 = _rms_norm(x, layer.post_attn_norm, cfg.rms_norm_eps)
                    r_logits = bf16_matmul_f32(h2, layer.router_w.t())
                    probs = torch.softmax(r_logits, dim=-1)
                    top_w, top_idx = torch.topk(probs, cfg.num_experts_per_tok, dim=-1)
                    top_w = top_w / (torch.sum(top_w, dim=-1, keepdim=True) + 1e-20)

                    sh_act = F.silu(layer.sh_gate(h2)) * layer.sh_up(h2)
                    sh_y = layer.sh_down(sh_act)
                    sg = (h2 * layer.sh_gate_w.to(torch.float32).unsqueeze(0)).sum(dim=-1)
                    sh_out = sh_y * torch.sigmoid(sg).unsqueeze(-1)

            # Skip dummy padded tokens [vlen..T-1] in MoE routing to avoid spurious H2D misses!
            layer_base = il * cfg.num_experts
            if T == 1 and use_cm_add:
                e_list = top_idx[0].tolist()
                flat_slots = self.expert_pool.ensure_resident_batch([layer_base + int(e) for e in e_list])
                x_new = eval_int4_g64_colmajor_decode_and_add_pallas(
                    self.expert_pool.hbm_pool, flat_slots, h2[0], top_w[0], x, sh_out, self.expert_layout
                )
                x = x_new if x_new is not None else (x + self._eval_moe_tokens(h2, [flat_slots], top_w) + sh_out)
            else:
                top_idx_np = top_idx[:vlen].cpu().numpy()
                if il in self._pinned_base_t:
                    slot_mat = [[layer_base + int(e) for e in row] for row in top_idx_np]
                    self.expert_pool.record_pinned_hits(vlen * cfg.num_experts_per_tok)
                    routed_v = self._eval_moe_tokens(h2[:vlen], slot_mat, top_w[:vlen])
                else:
                    parts = []
                    dyn_slots = max(cfg.num_experts_per_tok, self.expert_pool.hbm_slots - self.expert_pool.pinned_slots)
                    step_t = max(1, min(vlen, max(1, dyn_slots // cfg.num_experts_per_tok)))
                    for t0 in range(0, vlen, step_t):
                        t1 = min(vlen, t0 + step_t)
                        sub_idx = top_idx_np[t0:t1]
                        flat_gids = [layer_base + int(e) for e in sub_idx.reshape(-1)]
                        flat_slots = self.expert_pool.ensure_resident_batch(flat_gids)
                        slot_mat = [
                            flat_slots[r * cfg.num_experts_per_tok : (r + 1) * cfg.num_experts_per_tok]
                            for r in range(t1 - t0)
                        ]
                        parts.append(self._eval_moe_tokens(h2[t0:t1], slot_mat, top_w[t0:t1]))
                    routed_v = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                if vlen < T:
                    routed = F.pad(routed_v, (0, 0, 0, T - vlen))
                else:
                    routed = routed_v
                x = x + routed + sh_out
            record_layer(f"layer.{il:02d}", x)

        cache.seq_len += vlen
        x_sel = x[vlen - 1 : vlen] if return_last_only else x[:vlen]
        h_fin = _rms_norm(x_sel, self.output_norm, cfg.rms_norm_eps)
        if use_fast and self.lm_head_i4_p_cm is not None and self.lm_head_i4_s_cm is not None:
            pal_logits = pallas_int4_g64_colmajor_linear_fast(
                h_fin, self.lm_head_i4_p_cm, self.lm_head_i4_s_cm, cfg.vocab_size, cfg.hidden_size
            )
            if pal_logits is not None:
                return pal_logits
        if use_fast and self.lm_head_cm is not None:
            if int(h_fin.shape[0]) == 1:
                pal_logits = pallas_int8_colmajor_gemv_fast(h_fin, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                if pal_logits is not None:
                    return pal_logits
            return bf16_matmul_f32(h_fin, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        assert self.lm_head is not None
        return self.lm_head(h_fin)

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        hbm_expert_gb: float = 7.0,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Qwen36Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        reader = GgufModelReader(gguf_path)
        cfg = Qwen36Config.from_gguf(reader)
        from siphon.kernels import is_fast_mode

        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(
            2 * cfg.moe_intermediate_size, cfg.hidden_size, cfg.hidden_size, cfg.moe_intermediate_size
        )
        layout = pair_int4_g64_layout(
            2 * cfg.moe_intermediate_size, cfg.hidden_size, cfg.hidden_size, cfg.moe_intermediate_size, colmajor=use_cm
        )
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_hidden_layers * cfg.num_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Qwen3.6/Ornith ({reader.arch}) from {gguf_path} on {dev} "
            f"(INT4-g64 slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)} / {total_experts})"
        )

        def load_i8(name: str) -> _Int8Linear:
            q, s = reader.get_int8(name)
            return _Int8Linear(
                torch.from_numpy(q).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.bfloat16)

        from siphon.kernels import is_fast_mode, pallas_int8_colmajor_pad_out

        fast_tpu = is_fast_mode() and dev.type == "tpu"
        emb_q, emb_s = reader.get_int8("token_embd.weight")
        if fast_tpu:
            # Keep 0.47 GiB INT8 embedding table on host CPU to free TPU HBM for pinned expert layers
            embed_q = torch.from_numpy(emb_q).to(dtype=torch.int8)
            embed_scale = torch.from_numpy(emb_s).to(dtype=torch.float32)
        else:
            embed_q = torch.from_numpy(emb_q).to(device=dev, dtype=torch.int8)
            embed_scale = torch.from_numpy(emb_s).to(device=dev, dtype=torch.float32)
        output_norm = load_f32("output_norm.weight")
        lm_name = "output.weight" if reader.has_tensor("output.weight") else "token_embd.weight"

        lm_head: Optional[_Int8Linear] = None
        lm_head_cm = None
        lm_head_i4_p_cm = None
        lm_head_i4_s_cm = None
        if fast_tpu and (cfg.hidden_size % 128 == 0):
            lm_p_np, lm_s_np = reader.get_int4_g64(lm_name)
            p_cm_np, s_cm_np, _ = pack_int4_g64_colmajor_matrix(
                lm_p_np, lm_s_np, cfg.vocab_size, cfg.hidden_size, pad_out_mult=128
            )
            lm_head_i4_p_cm = torch.from_numpy(p_cm_np).to(device=dev, dtype=torch.int32)
            lm_head_i4_s_cm = torch.from_numpy(s_cm_np).to(device=dev, dtype=torch.int32)
            del lm_p_np, lm_s_np, p_cm_np, s_cm_np
        else:
            lm_q_np, lm_s_np = reader.get_int8(lm_name)
            lm_head = _Int8Linear(
                torch.from_numpy(lm_q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np

        layers: List[Qwen36LayerTrunk] = []
        for il in range(cfg.num_hidden_layers):
            p = f"blk.{il}"
            is_full = cfg.is_full(il)
            mixer: Dict[str, object] = {}
            if is_full:
                mixer["q_proj"] = load_i8(f"{p}.attn_q.weight")
                mixer["k_proj"] = load_i8(f"{p}.attn_k.weight")
                mixer["v_proj"] = load_i8(f"{p}.attn_v.weight")
                mixer["o_proj"] = load_i8(f"{p}.attn_output.weight")
                mixer["q_norm"] = load_f32(f"{p}.attn_q_norm.weight")
                mixer["k_norm"] = load_f32(f"{p}.attn_k_norm.weight")
            else:
                mixer["in_proj_qkv"] = load_i8(f"{p}.attn_qkv.weight")
                mixer["in_proj_z"] = load_i8(f"{p}.attn_gate.weight")
                mixer["out_proj"] = load_i8(f"{p}.ssm_out.weight")
                mixer["w_alpha"] = load_bf16(f"{p}.ssm_alpha.weight")
                mixer["w_beta"] = load_bf16(f"{p}.ssm_beta.weight")
                cw = reader.get_f32(f"{p}.ssm_conv1d.weight").reshape(-1, cfg.ssm_conv_kernel)
                mixer["conv1d"] = torch.from_numpy(cw).to(device=dev, dtype=torch.float32)
                mixer["ssm_a"] = load_f32(f"{p}.ssm_a")
                mixer["dt_bias"] = load_f32(f"{p}.ssm_dt.bias")
                mixer["ssm_norm"] = load_f32(f"{p}.ssm_norm.weight")

            layers.append(
                Qwen36LayerTrunk(
                    is_full=is_full,
                    attn_norm=load_f32(f"{p}.attn_norm.weight"),
                    post_attn_norm=load_f32(f"{p}.post_attention_norm.weight"),
                    mixer=mixer,
                    router_w=load_bf16(f"{p}.ffn_gate_inp.weight"),
                    sh_gate=load_i8(f"{p}.ffn_gate_shexp.weight"),
                    sh_up=load_i8(f"{p}.ffn_up_shexp.weight"),
                    sh_down=load_i8(f"{p}.ffn_down_shexp.weight"),
                    sh_gate_w=load_f32(f"{p}.ffn_gate_inp_shexp.weight").reshape(-1),
                )
            )
            if (il + 1) % 10 == 0:
                print(f"[siphon/torch]   loaded qwen35moe trunk layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        slab_name = "qwen36_experts_cm.slab" if use_cm else "qwen36_experts.slab"
        slab_path = Path(cache_dir) / slab_name if cache_dir else None
        # Permanently pin prefix layers when HBM pool has >= 2048 slots headroom for dynamic LRU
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
            model_uid=f"qwen36_{'cm_' if use_cm else ''}{Path(gguf_path).stem[:20]}",
            ssd_slab_path=slab_path,
            pinned_slots=pinned_slots,
            device=dev,
        )

        # Pack routed experts using 24-core OpenMP fused GGUF -> INT4-g64!
        if not pool.warm_booted:
            E = cfg.num_experts
            for il in range(cfg.num_hidden_layers):
                p = f"blk.{il}"
                gp, gs = reader.get_all_experts_int4_g64(f"{p}.ffn_gate_exps.weight")
                up, us = reader.get_all_experts_int4_g64(f"{p}.ffn_up_exps.weight")
                dp, ds = reader.get_all_experts_int4_g64(f"{p}.ffn_down_exps.weight")

                # Concatenate gate + up into [E, 2*I, ...]
                gu_p = np.concatenate([gp, up], axis=1)
                gu_s = np.concatenate([gs, us], axis=1)
                del gp, gs, up, us

                if use_cm:
                    C, st1, st2 = layout["C"], layout["st1"], layout["st2"]
                    packed = np.zeros((E, slot_rows, slot_cols), dtype=np.int32)
                    packed[:, layout["gu_p_r0"] : layout["gu_p_r0"] + layout["gu_p_nr"], :] = (
                        np.ascontiguousarray(gu_p).view(np.int32).reshape(E, st1, C, layout["kw1"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
                    )
                    packed[:, layout["gu_s_r0"] : layout["gu_s_r0"] + layout["gu_s_real"], :] = (
                        np.ascontiguousarray(gu_s).view(np.int32).reshape(E, st1, C, layout["ks1"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
                    )
                    packed[:, layout["dn_p_r0"] : layout["dn_p_r0"] + layout["dn_p_nr"], :] = (
                        np.ascontiguousarray(dp).view(np.int32).reshape(E, st2, C, layout["kw2"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
                    )
                    packed[:, layout["dn_s_r0"] : layout["dn_s_r0"] + layout["dn_s_real"], :] = (
                        np.ascontiguousarray(ds).view(np.int32).reshape(E, st2, C, layout["ks2"]).transpose(0, 1, 3, 2).reshape(E, -1, C)
                    )
                else:
                    buf = np.zeros((E, slot_bytes), dtype=np.uint8)
                    buf[:, layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = gu_p.reshape(E, -1)
                    buf[:, layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = gu_s.view(np.uint8).reshape(E, -1)
                    buf[:, layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dp.reshape(E, -1)
                    buf[:, layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = ds.view(np.uint8).reshape(E, -1)
                    packed = buf.view(np.int32).reshape(E, slot_rows, slot_cols)
                pool.populate_batch([pool.global_id(il, e) for e in range(E)], packed)
                del gu_p, gu_s, dp, ds, packed
                if (il + 1) % 10 == 0 or il == cfg.num_hidden_layers - 1:
                    print(f"[siphon/torch]   packed qwen35moe INT4-g64 experts layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        pool.finalize_loading()
        reader.close()
        sync_device(dev)
        print(f"[siphon/torch] qwen35moe ready in {time.perf_counter()-t0:.1f}s (backend={pool.backend_name})")
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            output_norm=output_norm,
            lm_head=lm_head,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            lm_head_cm=lm_head_cm,
            lm_head_i4_p_cm=lm_head_i4_p_cm,
            lm_head_i4_s_cm=lm_head_i4_s_cm,
            device=dev,
        )
