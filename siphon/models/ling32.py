"""Ling 3.2 Air (`bailing_moe_v3_vl`) inference model in PyTorch + TorchTPU + google/tpu-sync.

Implements the exact Ling 3.2 Air architecture on TorchTPU (`device="tpu"`):
  - 42 layers (2 dense MLP + 40 group-routed MoE):
      35x KDA linear attention (H=32, hd=128, 4-tap causal conv1d+SiLU, L2-normed Q/K,
          per-channel diagonal decay `exp(-5.0 * sigmoid(exp(A_log) * (f + dt_bias)))`,
          delta-rule recurrence, RMSNorm + sigmoid(g) output gate)
      7x  MLA attention (layers 5, 11, 17, 23, 29, 35, 41: H=32, kv_lora=512,
          qk_nope=128, qk_rope=64 interleaved RoPE theta=6e6, v_head=128, head-wise sigmoid gate)
  - Group-routed MoE (512 routed experts, top-8, n_group=8, topk_group=4,
      sigmoid + expert_bias, routed_scale=2.5, optional SwiGLU limit, 1 shared expert)
  - Loads 6-section S_K containers with 3-tier TpuSyncExpertPool
    (Tier 1 TPU HBM <-> Tier 2 tpu-sync-torch Host DRAM <-> Tier 3 SSD slab).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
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
from siphon.sk_container_io import SkContainerReader, dequant_sk_sxd_to_int4_g64
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


@dataclass
class Ling32Config:
    n_layers: int = 42
    first_k_dense: int = 2
    layer_group_size: int = 6
    hidden_size: int = 2560
    dense_inter: int = 6144
    moe_inter: int = 768
    shared_inter: int = 768
    vocab_size: int = 157184
    n_heads: int = 32
    head_dim: int = 128
    kv_lora_rank: int = 512
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    n_experts: int = 512
    top_k: int = 8
    n_group: int = 8
    topk_group: int = 4
    conv_k: int = 4
    routed_scale: float = 2.5
    rms_eps: float = 1e-6
    kda_lower_bound: float = -5.0
    rope_theta: float = 6_000_000.0
    eos_token_id: int = 156895
    expert_lim: List[float] = field(default_factory=list)
    share_lim: List[float] = field(default_factory=list)

    def is_mla(self, il: int) -> bool:
        return (il + 1) % self.layer_group_size == 0

    def is_moe(self, il: int) -> bool:
        return il >= self.first_k_dense

    @property
    def n_moe(self) -> int:
        return self.n_layers - self.first_k_dense

    def routed_limit(self, il: int) -> float:
        return self.expert_lim[il] if il < len(self.expert_lim) else 0.0

    def shared_limit(self, il: int) -> float:
        return self.share_lim[il] if il < len(self.share_lim) else 0.0

    @classmethod
    def from_manifest(cls, manifest: dict) -> "Ling32Config":
        cfg = manifest.get("config", {})
        tc = cfg.get("text_config", cfg)
        n_layers = int(tc.get("num_hidden_layers", 42))
        e_lim = tc.get("expert_swiglu_limit", tc.get("routed_swiglu_limit", []))
        s_lim = tc.get("shared_swiglu_limit", [])
        if isinstance(e_lim, (int, float)):
            e_lim = [float(e_lim)] * n_layers
        if isinstance(s_lim, (int, float)):
            s_lim = [float(s_lim)] * n_layers
        moe_i = int(tc.get("moe_intermediate_size", 768))
        return cls(
            n_layers=n_layers,
            first_k_dense=int(tc.get("first_k_dense_replace", 2)),
            layer_group_size=int(tc.get("layer_group_size", 6)),
            hidden_size=int(tc.get("hidden_size", 2560)),
            dense_inter=int(tc.get("intermediate_size", 6144)),
            moe_inter=moe_i,
            shared_inter=int(tc.get("moe_shared_expert_intermediate_size", moe_i)),
            vocab_size=int(tc.get("vocab_size", 157184)),
            n_heads=int(tc.get("num_attention_heads", 32)),
            head_dim=int(tc.get("linear_head_dim", tc.get("head_dim", 128))),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_dim=int(tc.get("qk_nope_head_dim", 128)),
            qk_rope_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 128)),
            n_experts=int(tc.get("num_experts", 512)),
            top_k=int(tc.get("num_experts_per_tok", 8)),
            n_group=int(tc.get("n_group", 8)),
            topk_group=int(tc.get("topk_group", 4)),
            conv_k=int(tc.get("short_conv_kernel_size", 4)),
            routed_scale=float(tc.get("routed_scaling_factor", 2.5)),
            rms_eps=float(tc.get("rms_norm_eps", 1e-6)),
            kda_lower_bound=float(tc.get("kda_decay_lower_bound", -5.0)),
            rope_theta=float(tc.get("rope_theta", 6_000_000.0)),
            eos_token_id=int(tc.get("eos_token_id", cfg.get("eos_token_id", 156895))),
            expert_lim=[float(v) for v in (e_lim or [])],
            share_lim=[float(v) for v in (s_lim or [])],
        )


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf * inv * w.to(torch.float32)


def _apply_interleaved_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [T, ..., rope_dim], interleaved pairs (2j, 2j+1)
    d = x.shape[-1]
    idx = torch.arange(0, d, 2, dtype=torch.float32, device=x.device)
    freqs = 1.0 / (theta ** (idx / float(d)))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    return torch.stack([xe * cos - xo * sin, xo * cos + xe * sin], dim=-1).reshape_as(x)


def _swiglu_lim(g: torch.Tensor, u: torch.Tensor, lim: float = 0.0) -> torch.Tensor:
    if lim > 0.0:
        g = torch.clamp(g, max=lim)
        u = torch.clamp(u, min=-lim, max=lim)
    return F.silu(g) * u


class Int8Lin(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class Ling32Layer(nn.Module):
    def __init__(
        self,
        is_mla: bool,
        is_moe: bool,
        in_ln: torch.Tensor,
        post_ln: torch.Tensor,
        mods: nn.ModuleDict,
        bufs: Dict[str, torch.Tensor],
    ):
        super().__init__()
        self.is_mla = is_mla
        self.is_moe = is_moe
        self.register_buffer("in_ln", in_ln, persistent=False)
        self.register_buffer("post_ln", post_ln, persistent=False)
        self.mods = mods
        for k, v in bufs.items():
            self.register_buffer(k, v, persistent=False)


@dataclass
class Ling32Cache:
    max_ctx: int
    kda_q_conv: List[Optional[torch.Tensor]]
    kda_k_conv: List[Optional[torch.Tensor]]
    kda_v_conv: List[Optional[torch.Tensor]]
    kda_state: List[Optional[torch.Tensor]]
    mla_kv: List[Optional[torch.Tensor]]  # [max_ctx, kv_lora + qk_rope]
    slot_ids: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: Ling32Config, max_ctx: int = 2048, device: Optional[torch.device] = None) -> "Ling32Cache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        C = cfg.n_heads * cfg.head_dim
        kda_q, kda_k, kda_v, kda_s, mla_kv = [], [], [], [], []
        for il in range(cfg.n_layers):
            if cfg.is_mla(il):
                kda_q.append(None); kda_k.append(None); kda_v.append(None); kda_s.append(None)
                mla_kv.append(torch.zeros((max_ctx, cfg.kv_lora_rank + cfg.qk_rope_dim), dtype=kv_dtype, device=dev))
            else:
                kda_q.append(torch.zeros((3, C), dtype=torch.float32, device=dev))
                kda_k.append(torch.zeros((3, C), dtype=torch.float32, device=dev))
                kda_v.append(torch.zeros((3, C), dtype=torch.float32, device=dev))
                kda_s.append(torch.zeros((cfg.n_heads, cfg.head_dim, cfg.head_dim), dtype=torch.float32, device=dev))
                mla_kv.append(None)
        return cls(max_ctx, kda_q, kda_k, kda_v, kda_s, mla_kv, torch.arange(max_ctx, dtype=torch.long, device=dev), 0)


def _conv4_silu(x: torch.Tensor, w: torch.Tensor, hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    T = x.shape[0]
    ext = torch.cat([hist, x.to(torch.float32)], dim=0)
    y = (
        ext[0:T] * w[:, 0].unsqueeze(0)
        + ext[1 : T + 1] * w[:, 1].unsqueeze(0)
        + ext[2 : T + 2] * w[:, 2].unsqueeze(0)
        + ext[3 : T + 3] * w[:, 3].unsqueeze(0)
    )
    return F.silu(y), ext[T : T + 3].clone()


class Ling32Model(nn.Module):
    """Full Ling 3.2 Air model on TorchTPU + google/tpu-sync."""

    def __init__(
        self,
        cfg: Ling32Config,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        final_norm: torch.Tensor,
        lm_head: Int8Lin,
        layers: List[Ling32Layer],
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        lm_head_cm: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else embed_q.device
        self.register_buffer("embed_q", embed_q, persistent=False)
        self.register_buffer("embed_scale", embed_scale, persistent=False)
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.lm_head = lm_head
        if lm_head_cm is not None:
            self.register_buffer("lm_head_cm", lm_head_cm, persistent=False)
        else:
            self.lm_head_cm = None
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout

    def create_cache(self, max_ctx: int = 2048) -> Ling32Cache:
        return Ling32Cache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _run_kda(self, layer: Ling32Layer, il: int, h: torch.Tensor, cache: Ling32Cache) -> torch.Tensor:
        cfg = self.cfg
        T = h.shape[0]
        H, hd = cfg.n_heads, cfg.head_dim
        C = H * hd
        m = layer.mods

        q_raw = m["q_proj"](h)
        k_raw = m["k_proj"](h)
        v_raw = m["v_proj"](h)
        f_raw = m["f_proj"](h)
        g_raw = m["g_proj"](h)
        beta_raw = bf16_matmul_f32(h, layer.get_buffer("b_proj").t())

        q_c, cache.kda_q_conv[il] = _conv4_silu(q_raw, layer.get_buffer("q_conv1d"), cache.kda_q_conv[il])
        k_c, cache.kda_k_conv[il] = _conv4_silu(k_raw, layer.get_buffer("k_conv1d"), cache.kda_k_conv[il])
        v_c, cache.kda_v_conv[il] = _conv4_silu(v_raw, layer.get_buffer("v_conv1d"), cache.kda_v_conv[il])

        q = q_c.reshape(T, H, hd)
        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(hd))
        k = k_c.reshape(T, H, hd)
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-6)
        v = v_c.reshape(T, H, hd)

        a_exp = torch.exp(layer.get_buffer("A_log")).reshape(1, H, 1)
        dt_b = layer.get_buffer("dt_bias").reshape(1, H, hd)
        # Per-channel diagonal decay: exp(kda_lower_bound * sigmoid(exp(A_log) * (f + dt_bias)))
        decay = torch.exp(cfg.kda_lower_bound * torch.sigmoid(a_exp * (f_raw.reshape(T, H, hd) + dt_b)))
        beta = torch.sigmoid(beta_raw)  # [T, H]

        S = cache.kda_state[il]  # [H, hd_k, hd_v]
        from siphon.kernels import is_fast_mode, kda_recurrence_fast

        if is_fast_mode() and self.device.type == "tpu":
            o, S = kda_recurrence_fast(q, k, v, decay, beta, S)
            cache.kda_state[il] = S
        else:
            outs = []
            for t in range(T):
                S = S * decay[t].unsqueeze(-1)  # decay on key dim d
                kt = k[t]                       # [H, hd]
                vt = v[t]                       # [H, hd]
                qt = q[t]                       # [H, hd]
                pred = (S * kt.unsqueeze(-1)).sum(dim=1)
                delta = beta[t].unsqueeze(-1) * (vt - pred)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(1)
                ot = (S * qt.unsqueeze(-1)).sum(dim=1)
                outs.append(ot)
            cache.kda_state[il] = S
            o = torch.stack(outs, dim=0)  # [T, H, hd]
        o_n = _rms_norm(o, layer.get_buffer("o_norm").reshape(1, 1, hd), cfg.rms_eps)
        y = (o_n * torch.sigmoid(g_raw.reshape(T, H, hd))).reshape(T, C)
        return m["o_proj"](y)

    def _run_mla(self, layer: Ling32Layer, il: int, h: torch.Tensor, cache: Ling32Cache, pos_start: int) -> torch.Tensor:
        cfg = self.cfg
        T = h.shape[0]
        H, nope, rope, kv_lora, vhead = cfg.n_heads, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.kv_lora_rank, cfg.v_head_dim
        m = layer.mods

        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)
        q = m["q_proj"](h).reshape(T, H, nope + rope)
        q_nope = q[:, :, :nope]
        q_rope = _apply_interleaved_rope(q[:, :, nope:], positions, cfg.rope_theta)

        kva = m["kv_a_proj"](h)  # [T, kv_lora + rope]
        c_kv = _rms_norm(kva[:, :kv_lora], layer.get_buffer("kva_ln"), cfg.rms_eps)
        k_rope = _apply_interleaved_rope(kva[:, kv_lora:], positions, cfg.rope_theta)
        kv_row = torch.cat([c_kv, k_rope], dim=-1).to(torch.float32)

        kv_cache = cache.mla_kv[il]
        kv_cache[positions] = kv_row.to(kv_cache.dtype)
        cap = kv_cache.shape[0]
        c_all = kv_cache[:, :kv_lora]  # [cap, kv_lora] bf16
        kr_all = kv_cache[:, kv_lora:] # [cap, rope] bf16

        # Absorbed MLA attention (avoids expanding K/V across cap!)
        wk_b = layer.get_buffer("wk_b")  # [H, nope, kv_lora] bf16
        wv_b = layer.get_buffer("wv_b")  # [H, vhead, kv_lora] bf16
        q_abs = bf16_einsum_f32("thn,hnl->thl", q_nope, wk_b)  # [T, H, kv_lora]

        scale = 1.0 / math.sqrt(float(nope + rope))
        scores_nope = bf16_einsum_f32("thl,sl->ths", q_abs, c_all)
        scores_rope = bf16_einsum_f32("thr,sr->ths", q_rope, kr_all)
        scores = (scores_nope + scores_rope) * scale

        slot_ids = torch.arange(cap, dtype=torch.long, device=self.device)
        causal = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
        scores = torch.where(causal.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        probs = torch.softmax(scores, dim=-1)

        ctx_lat = bf16_einsum_f32("ths,sl->thl", probs, c_all)  # [T, H, kv_lora]
        attn_out = bf16_einsum_f32("thl,hvl->thv", ctx_lat, wv_b)  # [T, H, vhead]

        gate_logit = bf16_matmul_f32(h, layer.get_buffer("g_proj").t())  # [T, H]
        attn_out = (attn_out * torch.sigmoid(gate_logit).unsqueeze(-1)).reshape(T, H * vhead)
        return m["dense"](attn_out)

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Ling32Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids = torch.tensor([int(t) for t in token_ids], dtype=torch.long, device=self.device)
        T = int(ids.shape[0])
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg

        from siphon.kernels import (
            eval_int4_g64_colmajor_decode_and_add_pallas,
            is_fast_mode,
            ling32_kda_block_fast,
            ling32_mla_post_fast,
            ling32_mla_pre_fast,
            ling32_router_shared_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        use_cm_add = use_fast and bool(self.expert_layout.get("colmajor", False))
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        x = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        record_layer("embed", x)

        for il, layer in enumerate(self.layers):
            if use_fast:
                if layer.is_mla:
                    q_abs, q_rope, kv_row, gate_logit = ling32_mla_pre_fast(x, layer, positions, cfg)
                    kv_cache = cache.mla_kv[il]
                    kv_cache[positions] = kv_row.to(kv_cache.dtype)
                    x = ling32_mla_post_fast(
                        x, q_abs, q_rope, gate_logit, kv_cache, positions, cache.slot_ids, layer, cfg
                    )
                else:
                    x, cache.kda_q_conv[il], cache.kda_k_conv[il], cache.kda_v_conv[il], cache.kda_state[il] = (
                        ling32_kda_block_fast(
                            x, layer,
                            cache.kda_q_conv[il], cache.kda_k_conv[il], cache.kda_v_conv[il],
                            cache.kda_state[il], cfg, valid_len=vlen,
                        )
                    )
            else:
                h = _rms_norm(x, layer.in_ln, cfg.rms_eps)
                if layer.is_mla:
                    x = x + self._run_mla(layer, il, h, cache, pos_start)
                else:
                    x = x + self._run_kda(layer, il, h, cache)

            if not layer.is_moe:
                h2 = _rms_norm(x, layer.post_ln, cfg.rms_eps)
                g = layer.mods["dense_gate"](h2)
                u = layer.mods["dense_up"](h2)
                x = x + layer.mods["dense_down"](_swiglu_lim(g, u, cfg.shared_limit(il)))
            else:
                if use_fast:
                    h2, top_idx, top_w, sh_out = ling32_router_shared_fast(
                        x, layer, cfg, sh_lim=cfg.shared_limit(il)
                    )
                else:
                    h2 = _rms_norm(x, layer.post_ln, cfg.rms_eps)
                    # Group-routed sigmoid MoE (n_group=8, topk_group=4, top-2 sum per group)
                    r_logits = bf16_matmul_f32(h2, layer.get_buffer("gate_w").t())
                    sig = torch.sigmoid(r_logits)
                    sc = sig + layer.get_buffer("gate_bias").unsqueeze(0)
                    E_g = cfg.n_experts // cfg.n_group
                    sc_g = sc.reshape(T, cfg.n_group, E_g)
                    top2_g, _ = torch.topk(sc_g, 2, dim=-1)
                    g_scores = top2_g.sum(dim=-1)  # [T, n_group]
                    _, top_g = torch.topk(g_scores, cfg.topk_group, dim=-1)
                    g_mask = torch.zeros((T, cfg.n_group), dtype=torch.bool, device=self.device)
                    g_mask.scatter_(1, top_g, True)
                    e_mask = g_mask.unsqueeze(-1).expand(T, cfg.n_group, E_g).reshape(T, cfg.n_experts)
                    sc_masked = torch.where(e_mask, sc, torch.full_like(sc, -1e30))
                    _, top_idx = torch.topk(sc_masked, cfg.top_k, dim=-1)
                    top_p = torch.gather(sig, -1, top_idx)
                    top_w = top_p * (cfg.routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))

                    # Shared expert
                    sh_g = layer.mods["sh_gate"](h2)
                    sh_u = layer.mods["sh_up"](h2)
                    sh_out = layer.mods["sh_down"](_swiglu_lim(sh_g, sh_u, cfg.shared_limit(il)))

                # Routed experts via 3-tier TpuSyncExpertPool
                moe_idx = il - cfg.first_k_dense
                layer_base = moe_idx * cfg.n_experts
                if T == 1 and use_cm_add:
                    e_list = top_idx[0].tolist()
                    flat_slots = self.expert_pool.ensure_resident_batch([layer_base + int(e) for e in e_list])
                    x_new = eval_int4_g64_colmajor_decode_and_add_pallas(
                        self.expert_pool.hbm_pool,
                        flat_slots,
                        h2[0],
                        top_w[0],
                        x,
                        sh_out,
                        self.expert_layout,
                        swiglu_limit=cfg.routed_limit(il),
                    )
                    if x_new is not None:
                        x = x_new
                    else:
                        routed = eval_int4_g64_moe_chunk(
                            self.expert_pool.hbm_pool, h2, [flat_slots], top_w, self.expert_layout,
                            chunk_k=cfg.top_k, swiglu_limit=cfg.routed_limit(il),
                        )
                        x = x + routed + sh_out
                else:
                    top_idx_np = top_idx[:vlen].cpu().numpy()
                    routed_parts = []
                    step_t = max(1, min(vlen, max(1, self.expert_pool.hbm_slots // cfg.top_k)))
                    for t0 in range(0, vlen, step_t):
                        t1 = min(vlen, t0 + step_t)
                        flat_gids = [layer_base + int(e) for e in top_idx_np[t0:t1].reshape(-1)]
                        flat_slots = self.expert_pool.ensure_resident_batch(flat_gids)
                        slot_mat = [
                            flat_slots[r * cfg.top_k : (r + 1) * cfg.top_k] for r in range(t1 - t0)
                        ]
                        routed_parts.append(
                            eval_int4_g64_moe_chunk(
                                self.expert_pool.hbm_pool,
                                h2[t0:t1],
                                slot_mat,
                                top_w[t0:t1],
                                self.expert_layout,
                                chunk_k=cfg.top_k,
                                swiglu_limit=cfg.routed_limit(il),
                            )
                        )
                    routed = routed_parts[0] if len(routed_parts) == 1 else torch.cat(routed_parts, dim=0)
                    if vlen < T:
                        pad_z = torch.zeros((T - vlen, cfg.hidden_size), dtype=routed.dtype, device=self.device)
                        routed = torch.cat([routed, pad_z], dim=0)
                    x = x + routed + sh_out
            record_layer(f"layer.{il:02d}", x)

        cache.seq_len += vlen
        x_sel = x[vlen - 1 : vlen] if return_last_only else x[:vlen]
        h_fin = _rms_norm(x_sel, self.final_norm, cfg.rms_eps)
        if use_fast and self.lm_head_cm is not None:
            from siphon.kernels import pallas_int8_colmajor_gemv_fast

            if int(h_fin.shape[0]) == 1:
                pal = pallas_int8_colmajor_gemv_fast(h_fin, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                if pal is not None:
                    return pal
            return bf16_matmul_f32(h_fin, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        return self.lm_head(h_fin)

    @classmethod
    def from_container(
        cls,
        container_path: str | Path,
        *,
        hbm_expert_gb: float = 6.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Ling32Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        container_path = Path(container_path)
        reader = SkContainerReader(container_path)
        cfg = Ling32Config.from_manifest(reader.manifest)

        from siphon.kernels import is_fast_mode

        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(
            2 * cfg.moe_inter, cfg.hidden_size, cfg.hidden_size, cfg.moe_inter
        )
        layout = pair_int4_g64_layout(
            2 * cfg.moe_inter, cfg.hidden_size, cfg.hidden_size, cfg.moe_inter, with_inv_sxd=True, colmajor=use_cm
        )
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.n_moe * cfg.n_experts
        hbm_slots = max(cfg.top_k * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Ling 3.2 Air from {container_path} on {dev} "
            f"(L={cfg.n_layers}, MoE={cfg.n_moe}x{cfg.n_experts}, INT4-g64 slot={slot_bytes/1e6:.2f} MB, "
            f"HBM pool={min(hbm_slots, total_experts)} / {total_experts})",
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

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_trunk_f32(name)).to(device=dev, dtype=torch.bfloat16)

        emb_q_np, emb_s_np = reader.get_trunk_int8("model.word_embeddings.weight")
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
        final_norm = load_f32("model.norm.weight").reshape(-1)

        layers: List[Ling32Layer] = []
        for il in range(cfg.n_layers):
            p = f"model.layers.{il}"
            pa = f"{p}.attention"
            in_ln = load_f32(f"{p}.input_layernorm.weight").reshape(-1)
            post_ln = load_f32(f"{p}.post_attention_layernorm.weight").reshape(-1)
            mods = nn.ModuleDict()
            bufs: Dict[str, torch.Tensor] = {}

            if cfg.is_mla(il):
                mods["q_proj"] = load_lin(f"{pa}.q_proj.weight")
                mods["kv_a_proj"] = load_lin(f"{pa}.kv_a_proj_with_mqa.weight")
                mods["dense"] = load_lin(f"{pa}.dense.weight")
                bufs["kva_ln"] = load_f32(f"{pa}.kv_a_layernorm.weight").reshape(-1)
                bufs["g_proj"] = load_bf16(f"{pa}.g_proj.weight")
                kv_b = reader.get_trunk_f32(f"{pa}.kv_b_proj.weight").reshape(
                    cfg.n_heads, cfg.qk_nope_dim + cfg.v_head_dim, cfg.kv_lora_rank
                )
                bufs["wk_b"] = torch.from_numpy(np.ascontiguousarray(kv_b[:, : cfg.qk_nope_dim, :])).to(
                    device=dev, dtype=torch.bfloat16
                )
                bufs["wv_b"] = torch.from_numpy(np.ascontiguousarray(kv_b[:, cfg.qk_nope_dim :, :])).to(
                    device=dev, dtype=torch.bfloat16
                )
            else:
                mods["q_proj"] = load_lin(f"{pa}.q_proj.weight")
                mods["k_proj"] = load_lin(f"{pa}.k_proj.weight")
                mods["v_proj"] = load_lin(f"{pa}.v_proj.weight")
                mods["f_proj"] = load_lin(f"{pa}.f_proj.weight")
                mods["g_proj"] = load_lin(f"{pa}.g_proj.weight")
                mods["o_proj"] = load_lin(f"{pa}.o_proj.weight")
                bufs["q_conv1d"] = load_f32(f"{pa}.q_conv1d.weight").reshape(-1, cfg.conv_k)
                bufs["k_conv1d"] = load_f32(f"{pa}.k_conv1d.weight").reshape(-1, cfg.conv_k)
                bufs["v_conv1d"] = load_f32(f"{pa}.v_conv1d.weight").reshape(-1, cfg.conv_k)
                bufs["b_proj"] = load_bf16(f"{pa}.b_proj.weight")
                bufs["A_log"] = load_f32(f"{pa}.A_log").reshape(-1)
                bufs["dt_bias"] = load_f32(f"{pa}.dt_bias").reshape(-1)
                bufs["o_norm"] = load_f32(f"{pa}.o_norm.weight").reshape(-1)

            if not cfg.is_moe(il):
                mods["dense_gate"] = load_lin(f"{p}.mlp.gate_proj.weight")
                mods["dense_up"] = load_lin(f"{p}.mlp.up_proj.weight")
                mods["dense_down"] = load_lin(f"{p}.mlp.down_proj.weight")
            else:
                bufs["gate_w"] = load_bf16(f"{p}.mlp.gate.weight")
                bufs["gate_bias"] = load_f32(f"{p}.mlp.gate.expert_bias").reshape(-1)
                mods["sh_gate"] = load_lin(f"{p}.mlp.shared_experts.gate_proj.weight")
                mods["sh_up"] = load_lin(f"{p}.mlp.shared_experts.up_proj.weight")
                mods["sh_down"] = load_lin(f"{p}.mlp.shared_experts.down_proj.weight")

            layers.append(Ling32Layer(cfg.is_mla(il), cfg.is_moe(il), in_ln, post_ln, mods, bufs))
            if (il + 1) % 10 == 0 or il == cfg.n_layers - 1:
                print(f"[siphon/torch]   loaded Ling 3.2 Air trunk layer {il+1}/{cfg.n_layers}", flush=True)

        # Build (moe_idx, expert_id) -> Section 3 directory index lookup for O(1) on-demand SSD loading
        D, I = cfg.hidden_size, cfg.moe_inter
        dir_lookup: Dict[int, int] = {}
        for moe_i in range(cfg.n_moe):
            for r_idx in range(cfg.n_experts):
                d_idx = moe_i * cfg.n_experts + r_idx
                eid = int(reader.experts[d_idx].expert_id)
                dir_lookup[moe_i * cfg.n_experts + eid] = d_idx

        def _load_ling32_expert(gid: int) -> np.ndarray:
            d_idx = dir_lookup[gid]
            ent, body = reader.read_expert_body(d_idx)
            raw_u8 = np.frombuffer(body, dtype=np.uint8)
            sxd = np.frombuffer(body[: 2 * I], dtype=np.float16).astype(np.float32)
            inv_sxd = (1.0 / np.where(np.abs(sxd) > 1e-12, sxd, 1.0)).astype(np.float32)
            gu_p, gu_s = dequant_sk_sxd_to_int4_g64(
                raw_u8[2 * I : ent.dn_offset], ent.gu_code_id, 2 * I, D, inv_sxd=None, fwht_size=128
            )
            dn_p, dn_s = dequant_sk_sxd_to_int4_g64(
                raw_u8[ent.dn_offset :], ent.dn_code_id, D, I, inv_sxd=None, fwht_size=128
            )
            return pack_pair_int4_g64_prequant(gu_p, gu_s, dn_p, dn_s, layout, inv_sxd=inv_sxd)

        pool = TpuSyncExpertPool(
            num_layers=cfg.n_moe,
            num_experts_per_layer=cfg.n_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"ling32_{'cm_' if use_cm else ''}{container_path.stem[:20]}",
            on_demand_loader=_load_ling32_expert,
            ssd_loader_workers=8,
            device=dev,
        )

        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 256))))
        # Keep reader open for on-demand Tier-3 S_K container SSD expert reads
        sync_device(dev)
        print(
            f"[siphon/torch] Ling 3.2 Air ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            final_norm=final_norm,
            lm_head=lm_head,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            lm_head_cm=lm_head_cm,
            device=dev,
        )
