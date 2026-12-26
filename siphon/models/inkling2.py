"""Inkling-2-Mini (inkling2_loop) inference model in PyTorch + TorchTPU + google/tpu-sync.

Implements the exact Inkling-2-Mini architecture on TorchTPU (`device="tpu"`):
  - 24 physical layers expanded to 48 virtual visits:
      Prelude (L0..5) -> Looped Core (L6..17 x 3 passes) -> Coda (L18..23)
  - AttnRes depth mixing with block boundary every 6 layers
  - 4x Rank-64 cross-pass controllers (attn, k, v, mlp) on core passes 1 & 2
  - 4-tap static + dynamic causal ShortConv on K, V, attention output, and MoE output
  - Hybrid SWA-1024 ring buffer + Global RelPos Sink GQA with L2-clip, V RMSNorm, log-pos tau
  - Dual NVFP4 (L0..19) + MXFP8 (L20..23) TpuSyncExpertPool with branchless VPU bit-decoders
  - SITU activation (beta=16, linear_bound=16) and logit softcap 30.0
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

from siphon.quant import (
    bf16_einsum_f32,
    bf16_matmul_f32,
    dequant_mxfp8_torch,
    dequant_nvfp4_torch,
    inkling2_expert_layout,
    inkling2_mxfp8_expert_layout,
    pack_inkling2_expert_mxfp8,
    pack_inkling2_expert_nvfp4,
    slice_blob_f32,
    slice_blob_u8,
)
from siphon.safetensors_io import SafetensorsModelReader
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


@dataclass
class Inkling2Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201088
    unpadded_vocab_size: int = 200019
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    rms_norm_eps: float = 1e-6
    situ_beta: float = 4.0
    situ_linear_bound: float = 25.0
    l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    routed_scaling_factor: float = 8.0
    logit_softcap: float = 30.0
    log_pos_n_floor: int = 8192
    log_pos_alpha: float = 0.1
    eos_token_id: int = 200006
    local_layer_ids: Tuple[int, ...] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
    )

    @property
    def is_swa(self) -> Tuple[bool, ...]:
        local_set = set(self.local_layer_ids)
        return tuple(i in local_set for i in range(self.num_hidden_layers))

    @classmethod
    def from_hf_config(cls, cfg: dict) -> "Inkling2Config":
        llm = cfg.get("llm_config", cfg.get("text_config", cfg))
        lc = llm.get("loop_config", {})
        local_ids = tuple(
            llm.get("local_layer_ids", [i for i in range(llm.get("num_hidden_layers", 24)) if i % 6 != 5])
        )
        return cls(
            hidden_size=llm.get("hidden_size", 2304),
            num_hidden_layers=llm.get("num_hidden_layers", 24),
            vocab_size=llm.get("vocab_size", 201088),
            unpadded_vocab_size=llm.get("unpadded_vocab_size", 200019),
            num_attention_heads=llm.get("num_attention_heads", 16),
            num_key_value_heads=llm.get("num_key_value_heads", 2),
            head_dim=llm.get("head_dim", 128),
            d_rel=llm.get("d_rel", llm.get("rel_pos_dim", 16)),
            rel_extent=llm.get("rel_extent", llm.get("rel_pos_extent", 1024)),
            sliding_window_size=llm.get("sliding_window_size", 1024),
            n_layers_per_attn_res_block=llm.get("n_layers_per_attn_res_block", 6),
            n_routed_experts=llm.get("n_routed_experts", llm.get("num_experts", 128)),
            num_experts_per_tok=llm.get("num_experts_per_tok", 8),
            intermediate_size=llm.get("intermediate_size", llm.get("moe_intermediate_size", 1152)),
            core_start=lc.get("core_start", llm.get("core_start", llm.get("middle_cycle_start", 6))),
            core_end=lc.get("core_end", llm.get("core_end", llm.get("middle_cycle_end", 18))),
            num_passes=lc.get("num_passes", llm.get("num_passes", llm.get("middle_cycle_repeats", 3))),
            gate_rank=lc.get("gate_rank", llm.get("gate_rank", llm.get("controller_rank", 64))),
            rms_norm_eps=llm.get("rms_norm_eps", 1e-6),
            situ_beta=llm.get("mlp_gate_softcap", llm.get("situ_beta", 4.0)),
            situ_linear_bound=llm.get("mlp_up_softcap", llm.get("situ_linear_bound", 25.0)),
            l2_clip_threshold=llm.get("qk_l2_clip_threshold", llm.get("l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=llm.get("rel_l2_clip_threshold", 8.0),
            routed_scaling_factor=llm.get("route_scale", llm.get("routed_scaling_factor", 8.0)),
            logit_softcap=llm.get("final_logit_softcapping", llm.get("logit_softcap", 30.0)),
            log_pos_n_floor=llm.get("log_scaling_n_floor", llm.get("log_pos_n_floor", 8192)),
            log_pos_alpha=llm.get("log_scaling_alpha", llm.get("log_pos_alpha", 0.1)),
            eos_token_id=llm.get("eos_token_id", cfg.get("eos_token_id", 200006)),
            local_layer_ids=local_ids,
        )


# ---------------------------------------------------------------------------
# Pure PyTorch / TorchTPU math primitives
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.to(torch.float32)
    return y


def _l2_clip(x: torch.Tensor, scale: Optional[torch.Tensor], threshold: float = 16.0) -> torch.Tensor:
    v = x.to(torch.float32) * scale.to(torch.float32) if scale is not None else x.to(torch.float32)
    norm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True)) + 1e-6
    factor = torch.clamp(threshold / norm, max=1.0)
    return v * factor


def _situ(gate: torch.Tensor, up: torch.Tensor, beta: float = 16.0, lb: float = 16.0) -> torch.Tensor:
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    g_act = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    u_act = lb * torch.tanh(u / lb)
    return g_act * u_act


def _attn_res_mix(
    blocks: Sequence[torch.Tensor], cur: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    squeeze_q = queries.ndim == 1
    q2 = queries.unsqueeze(0) if squeeze_q else queries  # [Q, D]
    all_states = torch.stack([*blocks, cur], dim=0)  # [S, T, D]
    normed = _rms_norm(all_states, None, eps)  # [S, T, D]
    D = cur.shape[-1]
    # scores: [T, Q, S] in exact VPU FP32
    normed_t = normed.permute(1, 0, 2)  # [T, S, D]
    scores = (normed_t.unsqueeze(1) * q2.to(torch.float32).unsqueeze(0).unsqueeze(2)).sum(dim=-1) / math.sqrt(D)
    weights = torch.softmax(scores, dim=-1)  # [T, Q, S]
    out = (weights.unsqueeze(-1) * normed_t.unsqueeze(1)).sum(dim=2)  # [T, Q, D]
    return out[:, 0, :] if squeeze_q else out


def _loop_control(
    cur: torch.Tensor,
    msg: torch.Tensor,
    w_down: torch.Tensor,
    w_gain: torch.Tensor,
    w_forget: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    cat = torch.cat([_rms_norm(cur, None, eps), _rms_norm(msg, None, eps)], dim=-1)
    gate = bf16_matmul_f32(cat, w_down.t())
    g = torch.tanh(bf16_matmul_f32(gate, w_gain.t()))
    f = torch.tanh(bf16_matmul_f32(gate, w_forget.t()))
    return (1.0 - f) * cur.to(torch.float32) + g * msg.to(torch.float32)


def _shortconv4_seq(
    x: torch.Tensor,
    static_w: torch.Tensor,
    hist: torch.Tensor,
    dynamic_taps: Optional[torch.Tensor] = None,
    n_heads: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal 4-tap ShortConv over x [T, C] with state hist [3, C] (rows: t-3, t-2, t-1)."""
    T, C = x.shape
    xf = x.to(torch.float32)
    hf = hist.to(torch.float32)
    ext = torch.cat([hf, xf], dim=0)  # [T + 3, C]
    x_l3 = ext[0:T]
    x_l2 = ext[1 : T + 1]
    x_l1 = ext[2 : T + 2]
    x_l0 = ext[3 : T + 3]

    sw = static_w.to(torch.float32)  # [C, 4]
    acc = x_l3 * sw[:, 0] + x_l2 * sw[:, 1] + x_l1 * sw[:, 2] + x_l0 * sw[:, 3]
    if dynamic_taps is not None:
        head_dim = C // n_heads
        dt = dynamic_taps.to(torch.float32).reshape(T, n_heads, 4)
        l0 = x_l0.reshape(T, n_heads, head_dim)
        l1 = x_l1.reshape(T, n_heads, head_dim)
        l2 = x_l2.reshape(T, n_heads, head_dim)
        l3 = x_l3.reshape(T, n_heads, head_dim)
        dyn = (
            l0 * dt[:, :, 0:1]
            + l1 * dt[:, :, 1:2]
            + l2 * dt[:, :, 2:3]
            + l3 * dt[:, :, 3:4]
        ).reshape(T, C)
        acc = acc + dyn
        scale = 1.0 / 3.0
    else:
        scale = 1.0 / math.sqrt(5.0)
    out = (x_l0 + acc) * scale
    new_hist = ext[T : T + 3].clone()
    return out, new_hist


# ---------------------------------------------------------------------------
# PyTorch Module containers
# ---------------------------------------------------------------------------

class LoopControllerWeights(nn.Module):
    def __init__(self, down_w: torch.Tensor, gain_w: torch.Tensor, forget_w: torch.Tensor):
        super().__init__()
        self.register_buffer("down_weight", down_w, persistent=False)
        self.register_buffer("gain_weight", gain_w, persistent=False)
        self.register_buffer("forget_weight", forget_w, persistent=False)


class Inkling2LayerTrunk(nn.Module):
    """Dense HBM-resident weights for one physical Inkling-2-Mini layer."""

    def __init__(self, params: Dict[str, torch.Tensor], is_swa: bool, has_controllers: bool):
        super().__init__()
        self.is_swa = is_swa
        self.has_controllers = has_controllers

        if is_swa:
            self.register_buffer("attn_norm", params["attn_norm"], persistent=False)
        else:
            self.register_buffer("q_input_norm", params["q_input_norm"], persistent=False)
            self.register_buffer("k_input_norm", params["k_input_norm"], persistent=False)
            self.register_buffer("v_input_norm", params["v_input_norm"], persistent=False)
            self.register_buffer("k_sconv_proj", params["k_sconv_proj"], persistent=False)
            self.register_buffer("v_sconv_proj", params["v_sconv_proj"], persistent=False)

        for name in (
            "wq", "wk", "wv", "wo", "wr", "attn_sink_proj", "gate_attn",
            "q_l2_scale", "rel_l2_scale", "rel_logits_proj",
            "attn_sconv", "mlp_sconv", "k_sconv_static", "v_sconv_static",
            "mlp_norm", "router_w", "router_b",
        ):
            self.register_buffer(name, params[name], persistent=False)

        if has_controllers:
            self.ctrl_attn = LoopControllerWeights(
                params["ctrl_attn_down"], params["ctrl_attn_gain"], params["ctrl_attn_forget"]
            )
            self.ctrl_k = LoopControllerWeights(
                params["ctrl_k_down"], params["ctrl_k_gain"], params["ctrl_k_forget"]
            )
            self.ctrl_v = LoopControllerWeights(
                params["ctrl_v_down"], params["ctrl_v_gain"], params["ctrl_v_forget"]
            )
            self.ctrl_mlp = LoopControllerWeights(
                params["ctrl_mlp_down"], params["ctrl_mlp_gain"], params["ctrl_mlp_forget"]
            )


@dataclass
class Inkling2Cache:
    """Mutable KV + ShortConv state across all 48 virtual visits."""

    max_ctx: int
    k_cache: List[torch.Tensor]
    v_cache: List[torch.Tensor]
    k_hist: List[torch.Tensor]
    v_hist: List[torch.Tensor]
    attn_hist: List[torch.Tensor]
    mlp_hist: List[torch.Tensor]
    slot_ids_swa: torch.Tensor
    slot_ids_full: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: Inkling2Config, max_ctx: int = 4096, device: Optional[torch.device] = None) -> "Inkling2Cache":
        dev = device if device is not None else get_device()
        is_swa = cfg.is_swa
        visit_is_swa: List[bool] = []
        for ip in range(cfg.core_start):
            visit_is_swa.append(is_swa[ip])
        for _ in range(cfg.num_passes):
            for ip in range(cfg.core_start, cfg.core_end):
                visit_is_swa.append(is_swa[ip])
        for ip in range(cfg.core_end, cfg.num_hidden_layers):
            visit_is_swa.append(is_swa[ip])

        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        k_cache, v_cache = [], []
        k_hist, v_hist, attn_hist, mlp_hist = [], [], [], []
        for swa in visit_is_swa:
            cap = cfg.sliding_window_size if swa else max_ctx
            k_cache.append(torch.zeros((cap, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.float32, device=dev))
            v_cache.append(torch.zeros((cap, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.float32, device=dev))
            k_hist.append(torch.zeros((3, kv_dim), dtype=torch.float32, device=dev))
            v_hist.append(torch.zeros((3, kv_dim), dtype=torch.float32, device=dev))
            attn_hist.append(torch.zeros((3, cfg.hidden_size), dtype=torch.float32, device=dev))
            mlp_hist.append(torch.zeros((3, cfg.hidden_size), dtype=torch.float32, device=dev))

        return cls(
            max_ctx=max_ctx,
            k_cache=k_cache,
            v_cache=v_cache,
            k_hist=k_hist,
            v_hist=v_hist,
            attn_hist=attn_hist,
            mlp_hist=mlp_hist,
            slot_ids_swa=torch.arange(cfg.sliding_window_size, dtype=torch.long, device=dev),
            slot_ids_full=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


class Inkling2Model(nn.Module):
    """Full Inkling-2-Mini model in PyTorch + TorchTPU + google/tpu-sync."""

    def __init__(
        self,
        cfg: Inkling2Config,
        embed_w: torch.Tensor,
        embed_norm_w: torch.Tensor,
        unembed_w: torch.Tensor,
        final_norm_w: torch.Tensor,
        attn_res_attn_q: List[torch.Tensor],
        attn_res_mlp_q: List[torch.Tensor],
        attn_res_out_q: torch.Tensor,
        cross_pass_msg_q: Dict[int, torch.Tensor],
        layers: List[Inkling2LayerTrunk],
        expert_pool: TpuSyncExpertPool,
        expert_layout: dict,
        mxfp8_pool: Optional[TpuSyncExpertPool] = None,
        mxfp8_layout: Optional[dict] = None,
        layer_expert_route: Optional[Dict[int, Tuple[str, int]]] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else embed_w.device
        self.register_buffer("embed_w", embed_w, persistent=False)
        self.register_buffer("embed_norm_w", embed_norm_w, persistent=False)
        self.register_buffer("unembed_w", unembed_w, persistent=False)
        self.register_buffer("final_norm_w", final_norm_w, persistent=False)
        self.attn_res_attn_q = attn_res_attn_q
        self.attn_res_mlp_q = attn_res_mlp_q
        self.register_buffer("attn_res_out_q", attn_res_out_q, persistent=False)
        self.cross_pass_msg_q = cross_pass_msg_q
        self.layers = nn.ModuleList(layers)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout
        self.mxfp8_pool = mxfp8_pool
        self.mxfp8_layout = mxfp8_layout
        self.layer_expert_route = (
            layer_expert_route
            if layer_expert_route is not None
            else {ip: ("nvfp4", ip) for ip in range(cfg.num_hidden_layers)}
        )

    def create_cache(self, max_ctx: int = 4096) -> Inkling2Cache:
        return Inkling2Cache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _eval_moe_tokens(
        self,
        mlp_in: torch.Tensor,
        pool: TpuSyncExpertPool,
        slot_mat: List[List[int]],
        top_w: torch.Tensor,
        pool_kind: str,
    ) -> torch.Tensor:
        """Compiled pure-int32 NVFP4/MXFP8 MoE evaluation (Tokamax ragged_dot prefill + single-graph decode)."""
        T, D = mlp_in.shape
        K = self.cfg.num_experts_per_tok
        x_b_all = mlp_in.to(torch.float32)  # [T, D]
        top_w_f = top_w.to(torch.float32)  # [T, K]
        is_mx8 = pool_kind == "mxfp8"
        lay = self.mxfp8_layout if is_mx8 else self.expert_layout
        assert lay is not None
        I = self.cfg.intermediate_size

        from siphon.kernels import (
            eval_mxfp8_experts_decode_fast,
            eval_mxfp8_moe_ragged,
            eval_nvfp4_experts_decode_fast,
            eval_nvfp4_moe_ragged,
            is_fast_mode,
        )

        if is_fast_mode() and self.device.type == "tpu":
            if T == 1:
                if is_mx8:
                    return eval_mxfp8_experts_decode_fast(
                        pool.hbm_pool, slot_mat[0], x_b_all[0], top_w_f[0], lay,
                        self.cfg.situ_beta, self.cfg.situ_linear_bound,
                    ).unsqueeze(0)
                return eval_nvfp4_experts_decode_fast(
                    pool.hbm_pool, slot_mat[0], x_b_all[0], top_w_f[0], lay,
                    self.cfg.situ_beta, self.cfg.situ_linear_bound,
                ).unsqueeze(0)
            ragged_out = (
                eval_mxfp8_moe_ragged(
                    pool.hbm_pool, x_b_all, slot_mat, top_w_f, lay,
                    self.cfg.situ_beta, self.cfg.situ_linear_bound,
                )
                if is_mx8
                else eval_nvfp4_moe_ragged(
                    pool.hbm_pool, x_b_all, slot_mat, top_w_f, lay,
                    self.cfg.situ_beta, self.cfg.situ_linear_bound,
                )
            )
            if ragged_out is not None:
                return ragged_out

        def _run_chunk(slot_ids_k: List[int], w_kt: torch.Tensor) -> torch.Tensor:
            idx_t = torch.tensor(slot_ids_k, dtype=torch.long, device=self.device)
            blobs = pool.hbm_pool.index_select(0, idx_t)  # [K, rows, 128]
            if is_mx8:
                w13 = dequant_mxfp8_torch(
                    slice_blob_u8(blobs, lay["w13_w_off"], lay["w13_w_bytes"]),
                    slice_blob_u8(blobs, lay["w13_s_off"], lay["w13_s_bytes"]),
                    2 * I,
                    D,
                )  # [K, 2*I, D]
                w2 = dequant_mxfp8_torch(
                    slice_blob_u8(blobs, lay["w2_w_off"], lay["w2_w_bytes"]),
                    slice_blob_u8(blobs, lay["w2_s_off"], lay["w2_s_bytes"]),
                    D,
                    I,
                )  # [K, D, I]
            else:
                hdr_f32 = slice_blob_f32(blobs, 0, 2)  # [K, 2]
                w13 = dequant_nvfp4_torch(
                    slice_blob_u8(blobs, lay["w13_p_off"], lay["w13_p_bytes"]),
                    slice_blob_u8(blobs, lay["w13_s_off"], lay["w13_s_bytes"]),
                    hdr_f32[:, 0],
                    2 * I,
                    D,
                )  # [K, 2*I, D]
                w2 = dequant_nvfp4_torch(
                    slice_blob_u8(blobs, lay["w2_p_off"], lay["w2_p_bytes"]),
                    slice_blob_u8(blobs, lay["w2_s_off"], lay["w2_s_bytes"]),
                    hdr_f32[:, 1],
                    D,
                    I,
                )  # [K, D, I]
            if T == 1:
                gu = bf16_einsum_f32("kid,d->ki", w13, x_b_all[0])  # [K, 2*I]
                act = _situ(gu[:, 0::2], gu[:, 1::2], self.cfg.situ_beta, self.cfg.situ_linear_bound)
                ye = bf16_einsum_f32("kdi,ki->kd", w2, act)  # [K, D]
                return (w_kt[:, 0].unsqueeze(-1) * ye).sum(dim=0).unsqueeze(0)
            gu = bf16_einsum_f32("kid,td->kti", w13, x_b_all)  # [K, T, 2*I]
            act = _situ(gu[..., 0::2], gu[..., 1::2], self.cfg.situ_beta, self.cfg.situ_linear_bound)
            ye = bf16_einsum_f32("kdi,kti->ktd", w2, act)  # [K, T, D]
            return (w_kt.unsqueeze(-1) * ye).sum(dim=0)

        if T == 1:
            return _run_chunk(slot_mat[0], top_w_f[0].unsqueeze(1))

        # Prefill: group unique slots into fixed chunks of K (zero shape variation across chunks)
        by_slot: Dict[int, List[Tuple[int, int]]] = {}
        for t in range(T):
            for k, sid in enumerate(slot_mat[t]):
                by_slot.setdefault(sid, []).append((t, k))

        top_w_np = top_w_f.cpu().numpy()
        unique_items = list(by_slot.items())
        out = torch.zeros((T, D), dtype=torch.float32, device=self.device)
        for c0 in range(0, len(unique_items), K):
            chunk = unique_items[c0 : c0 + K]
            sids = [sid for sid, _ in chunk]
            w_np = np.zeros((K, T), dtype=np.float32)
            for idx_in_c, (_, pairs) in enumerate(chunk):
                for t_i, k_i in pairs:
                    w_np[idx_in_c, t_i] += top_w_np[t_i, k_i]
            while len(sids) < K:
                sids.append(sids[0])
            w_t = torch.from_numpy(w_np).to(self.device)
            out = out + _run_chunk(sids, w_t)
            if self.device.type == "tpu" and len(unique_items) > K:
                torch.accelerator.synchronize()
        return out

    def _run_attn(
        self,
        layer: Inkling2LayerTrunk,
        in0: torch.Tensor,
        in1: torch.Tensor,
        in2: torch.Tensor,
        cache: Inkling2Cache,
        visit: int,
        pos_start: int,
        vlen: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        T = in0.shape[0]
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)
        k_cache = cache.k_cache[visit]
        v_cache = cache.v_cache[visit]
        cap = k_cache.shape[0]

        from siphon.kernels import inkling2_attn_post_fast, inkling2_attn_pre_fast, is_fast_mode

        if is_fast_mode() and self.device.type == "tpu":
            q_scaled, k, v, rel_logits, sinks, gate_a, kh_ext, vh_ext = inkling2_attn_pre_fast(
                layer, in0, in1, in2, cache.k_hist[visit], cache.v_hist[visit], positions, cfg
            )
            cache.k_hist[visit] = kh_ext[vlen : vlen + 3]
            cache.v_hist[visit] = vh_ext[vlen : vlen + 3]
            write_slots = (positions % cap) if layer.is_swa else positions
            k_cache[write_slots] = k.to(torch.float32)
            v_cache[write_slots] = v.to(torch.float32)
            slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
            a_sconv, ah_ext = inkling2_attn_post_fast(
                q_scaled, k_cache, v_cache, rel_logits, sinks, gate_a,
                positions, slot_ids, layer, cache.attn_hist[visit], cfg,
            )
            cache.attn_hist[visit] = ah_ext[vlen : vlen + 3]
            return a_sconv

        n_head, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = n_head // n_kv
        d_rel, rel_ext = cfg.d_rel, cfg.rel_extent
        inv_sqrt_hd = 1.0 / math.sqrt(hd)

        q_raw = bf16_matmul_f32(in0, layer.wq.t()).reshape(T, n_head, hd)
        k_raw = bf16_matmul_f32(in1, layer.wk.t())
        v_raw = bf16_matmul_f32(in2, layer.wv.t())
        rel_q_raw = bf16_matmul_f32(in0, layer.wr.t()).reshape(T, n_head, d_rel)
        sinks = bf16_matmul_f32(in0, layer.attn_sink_proj.t())  # [T, n_head]
        gate_a = bf16_matmul_f32(in0, layer.gate_attn.t())

        if layer.is_swa:
            k_dyn = v_dyn = None
        else:
            k_dyn = bf16_matmul_f32(in1, layer.k_sconv_proj.t())
            v_dyn = bf16_matmul_f32(in2, layer.v_sconv_proj.t())

        k_sc, new_kh = _shortconv4_seq(k_raw, layer.k_sconv_static, cache.k_hist[visit], k_dyn, n_kv)
        v_sc, new_vh = _shortconv4_seq(v_raw, layer.v_sconv_static, cache.v_hist[visit], v_dyn, n_kv)
        cache.k_hist[visit] = new_kh
        cache.v_hist[visit] = new_vh

        q_sc = layer.q_l2_scale.reshape(1, -1, hd) if layer.q_l2_scale.numel() == n_head * hd else layer.q_l2_scale.reshape(1, 1, hd)
        r_sc = layer.rel_l2_scale.reshape(1, -1, d_rel) if layer.rel_l2_scale.numel() == n_head * d_rel else layer.rel_l2_scale.reshape(1, 1, d_rel)
        q = _l2_clip(q_raw, q_sc, cfg.l2_clip_threshold)
        k = _l2_clip(k_sc.reshape(T, n_kv, hd), None, cfg.l2_clip_threshold)
        v = _rms_norm(v_sc.reshape(T, n_kv, hd), None, cfg.rms_norm_eps)
        rel_q = _l2_clip(rel_q_raw, r_sc, cfg.rel_l2_clip_threshold)

        if not layer.is_swa:
            r = torch.clamp((positions.to(torch.float32) + 1.0) / float(cfg.log_pos_n_floor), min=1.0)
            tau = 1.0 + cfg.log_pos_alpha * torch.log(r)  # [T]
            q = q * tau[:, None, None]
            rel_q = rel_q * tau[:, None, None]

        # rel_logits: [T, n_head, rel_extent + 1] with last entry = 0.0 for dist >= rel_extent
        rel_logits_base = bf16_einsum_f32("thd,dr->thr", rel_q, layer.rel_logits_proj)
        rel_logits = torch.cat(
            [rel_logits_base, torch.zeros((T, n_head, 1), dtype=torch.float32, device=self.device)],
            dim=-1,
        )

        q_scaled = q * inv_sqrt_hd

        if layer.is_swa:
            write_slots = positions % cap
            k_cache[write_slots] = k.to(torch.float32)
            v_cache[write_slots] = v.to(torch.float32)

            slot_ids = cache.slot_ids_swa
            dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
            key_pos = positions.unsqueeze(1) - dist
            valid = (key_pos >= 0) & (dist < cap)
            rel_idx = torch.clamp(dist, 0, rel_ext)
        else:
            k_cache[positions] = k.to(torch.float32)
            v_cache[positions] = v.to(torch.float32)

            key_pos = cache.slot_ids_full.unsqueeze(0)
            dist = positions.unsqueeze(1) - key_pos
            valid = dist >= 0
            rel_idx = torch.clamp(dist, 0, rel_ext)

        k_use = k_cache
        v_use = v_cache
        eff_cap = cap

        # GQA scores: [T, n_kv, n_rep, eff_cap]
        q_g = q_scaled.reshape(T, n_kv, n_rep, hd)
        scores = bf16_einsum_f32("tgrd,sgd->tgrs", q_g, k_use).reshape(T, n_head, eff_cap)

        # Add relative position bias
        rel_bias = torch.gather(
            rel_logits, 2, rel_idx.unsqueeze(1).expand(T, n_head, eff_cap)
        )
        scores = scores + rel_bias
        scores = torch.where(valid.unsqueeze(1), scores, torch.full_like(scores, -1e30))

        # Sink softmax: append sink logit, softmax, drop sink column
        scores_sink = torch.cat([scores, sinks.unsqueeze(-1)], dim=-1)
        probs = torch.softmax(scores_sink, dim=-1)[..., :-1]  # [T, n_head, eff_cap]

        attn_out = bf16_einsum_f32(
            "tgrs,sgd->tgrd",
            probs.reshape(T, n_kv, n_rep, eff_cap),
            v_use,
        ).reshape(T, n_head * hd)

        attn_out = attn_out * torch.sigmoid(gate_a)
        o_proj = bf16_matmul_f32(attn_out, layer.wo.t())
        a_sconv, new_ah = _shortconv4_seq(o_proj, layer.attn_sconv, cache.attn_hist[visit])
        cache.attn_hist[visit] = new_ah
        return a_sconv

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: Inkling2Cache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids = torch.tensor([int(t) for t in token_ids], dtype=torch.long, device=self.device)
        T = int(ids.shape[0])
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg

        from siphon.kernels import (
            bf16_linear_chunked_fast,
            inkling2_attn_res_mix_fast,
            inkling2_loop_ctrl_fast,
            inkling2_mlp_post_fast,
            inkling2_router_fast,
            is_fast_mode,
            rmsnorm_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        _mix = inkling2_attn_res_mix_fast if use_fast else _attn_res_mix
        _rn = rmsnorm_fast if use_fast else _rms_norm

        raw_emb = self.embed_w[ids]
        cur = _rn(raw_emb, self.embed_norm_w, cfg.rms_norm_eps)
        record_layer("embed", cur)

        blocks: List[torch.Tensor] = []
        visit = 0

        def run_visit(ip: int, msgs: Optional[torch.Tensor]) -> torch.Tensor:
            nonlocal cur, visit
            layer: Inkling2LayerTrunk = self.layers[ip]
            residual = cur

            # Depth mix (AttnRes)
            if ip > 0:
                q_res = self.attn_res_attn_q[ip - 1]
                mx = _mix(blocks, cur, q_res, cfg.rms_norm_eps)
                if layer.is_swa:
                    if mx.ndim == 3:
                        mx = mx[:, 0, :]
                    in0 = in1 = in2 = mx
                else:
                    in0, in1, in2 = mx[:, 0, :], mx[:, 1, :], mx[:, 2, :]
            else:
                in0 = in1 = in2 = cur

            if msgs is not None:
                if use_fast:
                    in0 = inkling2_loop_ctrl_fast(in0, msgs[:, 0, :], layer.ctrl_attn, cfg.rms_norm_eps)
                    in1 = inkling2_loop_ctrl_fast(in1, msgs[:, 1, :], layer.ctrl_k, cfg.rms_norm_eps)
                    in2 = inkling2_loop_ctrl_fast(in2, msgs[:, 2, :], layer.ctrl_v, cfg.rms_norm_eps)
                else:
                    in0 = _loop_control(
                        in0, msgs[:, 0, :],
                        layer.ctrl_attn.down_weight, layer.ctrl_attn.gain_weight, layer.ctrl_attn.forget_weight,
                        cfg.rms_norm_eps,
                    )
                    in1 = _loop_control(
                        in1, msgs[:, 1, :],
                        layer.ctrl_k.down_weight, layer.ctrl_k.gain_weight, layer.ctrl_k.forget_weight,
                        cfg.rms_norm_eps,
                    )
                    in2 = _loop_control(
                        in2, msgs[:, 2, :],
                        layer.ctrl_v.down_weight, layer.ctrl_v.gain_weight, layer.ctrl_v.forget_weight,
                        cfg.rms_norm_eps,
                    )

            if layer.is_swa:
                in0 = _rn(in0, layer.attn_norm, cfg.rms_norm_eps)
                if msgs is not None:
                    in1 = _rn(in1, layer.attn_norm, cfg.rms_norm_eps)
                    in2 = _rn(in2, layer.attn_norm, cfg.rms_norm_eps)
                else:
                    in1 = in2 = in0
            else:
                in0 = _rn(in0, layer.q_input_norm, cfg.rms_norm_eps)
                in1 = _rn(in1, layer.k_input_norm, cfg.rms_norm_eps)
                in2 = _rn(in2, layer.v_input_norm, cfg.rms_norm_eps)

            a_sconv = self._run_attn(layer, in0, in1, in2, cache, visit, pos_start, vlen)

            if ip % cfg.n_layers_per_attn_res_block == 0:
                blocks.append(residual)
                cur = a_sconv
            else:
                cur = residual + a_sconv

            # MoE sublayer
            residual = cur
            mlp_in = _mix(blocks, cur, self.attn_res_mlp_q[ip], cfg.rms_norm_eps)
            if mlp_in.ndim == 3:
                mlp_in = mlp_in[:, 0, :]
            if msgs is not None:
                if use_fast:
                    mlp_in = inkling2_loop_ctrl_fast(mlp_in, msgs[:, 3, :], layer.ctrl_mlp, cfg.rms_norm_eps)
                else:
                    mlp_in = _loop_control(
                        mlp_in, msgs[:, 3, :],
                        layer.ctrl_mlp.down_weight, layer.ctrl_mlp.gain_weight, layer.ctrl_mlp.forget_weight,
                        cfg.rms_norm_eps,
                    )

            if use_fast:
                mlp_in, top_idx, top_w = inkling2_router_fast(
                    mlp_in, layer, top_k=cfg.num_experts_per_tok,
                    routed_scale=cfg.routed_scaling_factor, eps=cfg.rms_norm_eps,
                )
            else:
                mlp_in = _rms_norm(mlp_in, layer.mlp_norm, cfg.rms_norm_eps)
                r_logits = bf16_matmul_f32(mlp_in, layer.router_w.t())
                probs = torch.sigmoid(r_logits)
                scores = probs + layer.router_b.to(torch.float32).unsqueeze(0)
                _, top_idx = torch.topk(scores, cfg.num_experts_per_tok, dim=-1)
                top_p = torch.gather(probs, -1, top_idx)
                top_w = top_p * (cfg.routed_scaling_factor / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
            top_idx_np = top_idx[:vlen].cpu().numpy()

            pool_kind, pool_layer_idx = self.layer_expert_route[ip]
            active_pool = self.mxfp8_pool if pool_kind == "mxfp8" else self.expert_pool
            assert active_pool is not None
            layer_base = pool_layer_idx * cfg.n_routed_experts

            # Process in sub-chunks so all active experts fit HBM pool simultaneously
            moe_parts = []
            step_t = max(1, min(vlen, max(1, active_pool.hbm_slots // cfg.num_experts_per_tok)))
            for t0 in range(0, vlen, step_t):
                t1 = min(vlen, t0 + step_t)
                sub_idx = top_idx_np[t0:t1]
                flat_gids = [layer_base + int(e) for e in sub_idx.reshape(-1)]
                flat_slots = active_pool.ensure_resident_batch(flat_gids)
                slot_mat = [
                    flat_slots[r * cfg.num_experts_per_tok : (r + 1) * cfg.num_experts_per_tok]
                    for r in range(t1 - t0)
                ]
                moe_parts.append(
                    self._eval_moe_tokens(mlp_in[t0:t1], active_pool, slot_mat, top_w[t0:t1], pool_kind)
                )
            moe_out = moe_parts[0] if len(moe_parts) == 1 else torch.cat(moe_parts, dim=0)
            if vlen < T:
                pad_z = torch.zeros((T - vlen, cfg.hidden_size), dtype=moe_out.dtype, device=self.device)
                moe_out = torch.cat([moe_out, pad_z], dim=0)

            if use_fast:
                cur, mh_ext = inkling2_mlp_post_fast(residual, moe_out, layer.mlp_sconv, cache.mlp_hist[visit])
                cache.mlp_hist[visit] = mh_ext[vlen : vlen + 3]
            else:
                m_sconv, new_mh = _shortconv4_seq(moe_out, layer.mlp_sconv, cache.mlp_hist[visit])
                cache.mlp_hist[visit] = new_mh
                cur = residual.to(torch.float32) + m_sconv
            record_layer(f"visit.{visit:02d}.layer.{ip:02d}", cur)
            visit += 1
            return cur

        # Prelude: L0..5
        for ip in range(cfg.core_start):
            run_visit(ip, None)

        # Looped Core: L6..17 x 3 passes
        prelude = cur
        prelude_blocks = list(blocks)
        for p_idx in range(cfg.num_passes):
            if p_idx > 0:
                bank = blocks[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)
            for ip in range(cfg.core_start, cfg.core_end):
                msgs = None
                if p_idx > 0:
                    msgs = _mix(bank, bank_out, self.cross_pass_msg_q[ip], cfg.rms_norm_eps)
                run_visit(ip, msgs)

        # Coda: L18..23
        for ip in range(cfg.core_end, cfg.num_hidden_layers):
            run_visit(ip, None)

        h_out = _mix(blocks, cur, self.attn_res_out_q, cfg.rms_norm_eps)
        if h_out.ndim == 3:
            h_out = h_out[:, 0, :]
        cache.seq_len += vlen
        h_sel = h_out[vlen - 1 : vlen] if return_last_only else h_out[:vlen]
        hn = _rms_norm(h_sel, self.final_norm_w, cfg.rms_norm_eps)
        if use_fast:
            z = bf16_linear_chunked_fast(hn, self.unembed_w, out_limit=cfg.unpadded_vocab_size)
        else:
            z_parts = []
            v_unpad = cfg.unpadded_vocab_size
            for r0 in range(0, v_unpad, 32768):
                r1 = min(v_unpad, r0 + 32768)
                z_parts.append(bf16_matmul_f32(hn, self.unembed_w[r0:r1].t()))
            z = torch.cat(z_parts, dim=-1)
        return cfg.logit_softcap * torch.tanh(z / cfg.logit_softcap)

    @classmethod
    def from_safetensors(
        cls,
        model_dir: str | Path,
        *,
        hbm_expert_gb: float = 5.5,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "Inkling2Model":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        reader = SafetensorsModelReader(model_dir)
        cfg = Inkling2Config.from_hf_config(reader.config)
        layout = inkling2_expert_layout(cfg.hidden_size, cfg.intermediate_size)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_hidden_layers * cfg.n_routed_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Inkling-2-Mini from {model_dir} on {dev} "
            f"(slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)} / {total_experts} experts)"
        )

        def load_bf16(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.bfloat16)

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        embed_w = load_bf16("model.llm.embed.weight")
        embed_norm_w = load_f32("model.llm.embed_norm.weight")
        unembed_w = load_bf16("model.llm.unembed.weight")
        final_norm_w = load_f32("model.llm.norm.weight")

        attn_res_attn_q = [
            load_f32(f"model.llm.attn_res.attn_queries.{i}")
            for i in range(cfg.num_hidden_layers - 1)
        ]
        attn_res_mlp_q = [
            load_f32(f"model.llm.attn_res.mlp_queries.{i}")
            for i in range(cfg.num_hidden_layers)
        ]
        attn_res_out_q = load_f32("model.llm.attn_res.output_query")
        q_cp = reader.get_f32("model.llm.middle_cycle_cross_pass_queries").reshape(-1, cfg.hidden_size)
        kv_cp = reader.get_f32("model.llm.middle_cycle_cross_pass_kv_queries").reshape(-1, cfg.hidden_size)
        cross_pass_msg_q: Dict[int, torch.Tensor] = {}
        for i, ip in enumerate(range(cfg.core_start, cfg.core_end)):
            mq = np.stack([q_cp[2 * i], kv_cp[2 * i], kv_cp[2 * i + 1], q_cp[2 * i + 1]], axis=0)
            cross_pass_msg_q[ip] = torch.from_numpy(np.ascontiguousarray(mq)).to(device=dev, dtype=torch.float32)

        is_swa = cfg.is_swa
        layers: List[Inkling2LayerTrunk] = []
        for ip in range(cfg.num_hidden_layers):
            p = f"model.llm.layers.{ip}"
            swa = is_swa[ip]
            has_ctrl = cfg.core_start <= ip < cfg.core_end
            d: Dict[str, torch.Tensor] = {
                "wq": load_bf16(f"{p}.attn.wq_du.weight"),
                "wk": load_bf16(f"{p}.attn.wk_dv.weight"),
                "wv": load_bf16(f"{p}.attn.wv_dv.weight"),
                "wo": load_bf16(f"{p}.attn.wo_ud.weight"),
                "wr": load_bf16(f"{p}.attn.wr_du.weight"),
                "attn_sink_proj": load_bf16(f"{p}.attn.attn_sink_proj.weight"),
                "gate_attn": load_bf16(f"{p}.attn.gate_attn.weight"),
                "q_l2_scale": load_f32(f"{p}.attn.q_l2_clip.scale"),
                "rel_l2_scale": load_f32(f"{p}.attn.rel_l2_clip.scale"),
                "rel_logits_proj": load_f32(f"{p}.attn.rel_logits_proj.proj"),
                "attn_sconv": torch.from_numpy(reader.get_f32(f"{p}.attn_sconv.weight").reshape(-1, 4)).to(device=dev, dtype=torch.float32),
                "mlp_sconv": torch.from_numpy(reader.get_f32(f"{p}.mlp_sconv.weight").reshape(-1, 4)).to(device=dev, dtype=torch.float32),
                "mlp_norm": load_f32(f"{p}.mlp_norm.weight"),
                "router_w": load_bf16(f"{p}.mlp.gate.weight"),
                "router_b": load_f32(f"{p}.mlp.gate.bias"),
            }
            if swa:
                d["attn_norm"] = load_f32(f"{p}.attn_norm.weight")
                d["k_sconv_static"] = torch.from_numpy(reader.get_f32(f"{p}.attn.k_sconv.weight").reshape(-1, 4)).to(device=dev, dtype=torch.float32)
                d["v_sconv_static"] = torch.from_numpy(reader.get_f32(f"{p}.attn.v_sconv.weight").reshape(-1, 4)).to(device=dev, dtype=torch.float32)
            else:
                d["q_input_norm"] = load_f32(f"{p}.q_input_norm.weight")
                d["k_input_norm"] = load_f32(f"{p}.k_input_norm.weight")
                d["v_input_norm"] = load_f32(f"{p}.v_input_norm.weight")
                # Global static_w is [4, kv_dim] lag 0..3 -> transpose & flip to [kv_dim, 4] lag 3..0
                kw = reader.get_f32(f"{p}.attn.k_sconv.static_w").T[:, ::-1].copy()
                vw = reader.get_f32(f"{p}.attn.v_sconv.static_w").T[:, ::-1].copy()
                d["k_sconv_static"] = torch.from_numpy(kw).to(device=dev, dtype=torch.float32)
                d["v_sconv_static"] = torch.from_numpy(vw).to(device=dev, dtype=torch.float32)
                d["k_sconv_proj"] = load_bf16(f"{p}.attn.k_sconv.weight_proj")
                d["v_sconv_proj"] = load_bf16(f"{p}.attn.v_sconv.weight_proj")

            if has_ctrl:
                for cname in ("attn", "k", "v", "mlp"):
                    cp = f"{p}.controllers.{cname}"
                    d[f"ctrl_{cname}_down"] = load_bf16(f"{cp}.down_weight")
                    d[f"ctrl_{cname}_gain"] = load_bf16(f"{cp}.gain_weight")
                    d[f"ctrl_{cname}_forget"] = load_bf16(f"{cp}.forget_weight")
            layers.append(Inkling2LayerTrunk(d, is_swa=swa, has_controllers=has_ctrl))

        nvfp4_layers: List[int] = []
        mxfp8_layers: List[int] = []
        layer_expert_route: Dict[int, Tuple[str, int]] = {}
        for ip in range(cfg.num_hidden_layers):
            ep = f"model.llm.layers.{ip}.mlp.experts"
            if reader.has_tensor(f"{ep}.w13_weight_amax"):
                layer_expert_route[ip] = ("nvfp4", len(nvfp4_layers))
                nvfp4_layers.append(ip)
            else:
                layer_expert_route[ip] = ("mxfp8", len(mxfp8_layers))
                mxfp8_layers.append(ip)

        mx_layout = (
            inkling2_mxfp8_expert_layout(cfg.hidden_size, cfg.intermediate_size)
            if mxfp8_layers
            else None
        )
        mx_slot_bytes = (
            mx_layout["slot_shape"][0] * mx_layout["slot_shape"][1] * 4
            if mx_layout is not None
            else 0
        )
        total_hbm_bytes = int(hbm_expert_gb * (1024**3))
        if mxfp8_layers:
            nv_total = len(nvfp4_layers) * cfg.n_routed_experts * slot_bytes
            mx_total = len(mxfp8_layers) * cfg.n_routed_experts * mx_slot_bytes
            nv_hbm_bytes = int(total_hbm_bytes * (nv_total / max(1, nv_total + mx_total)))
            mx_hbm_bytes = max(cfg.num_experts_per_tok * 2 * mx_slot_bytes, total_hbm_bytes - nv_hbm_bytes)
            nv_hbm_slots = max(cfg.num_experts_per_tok * 2, nv_hbm_bytes // slot_bytes)
            mx_hbm_slots = max(cfg.num_experts_per_tok * 2, mx_hbm_bytes // mx_slot_bytes)
        else:
            nv_hbm_slots = hbm_slots
            mx_hbm_slots = 0

        pool = TpuSyncExpertPool(
            num_layers=len(nvfp4_layers),
            num_experts_per_layer=cfg.n_routed_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=nv_hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid="inkling2_mini_nvfp4",
            device=dev,
        )

        mxfp8_pool: Optional[TpuSyncExpertPool] = None
        if mxfp8_layers and mx_layout is not None:
            mxfp8_pool = TpuSyncExpertPool(
                num_layers=len(mxfp8_layers),
                num_experts_per_layer=cfg.n_routed_experts,
                slot_shape=mx_layout["slot_shape"],
                hbm_slots=mx_hbm_slots,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                model_uid="inkling2_mini_mxfp8",
                device=dev,
            )

        if not pool.warm_booted:
            for local_i, ip in enumerate(nvfp4_layers):
                ep = f"model.llm.layers.{ip}.mlp.experts"
                w13_p = reader.get_raw_u8_or_np(f"{ep}.w13_weight")
                w13_s = reader.get_raw_u8_or_np(f"{ep}.w13_weight_scale")
                w13_amax = reader.get_f32(f"{ep}.w13_weight_amax")
                w13_den = float(reader.get_f32(f"{ep}.w13_weight_outer_scale_denominator").reshape(-1)[0])
                w2_p = reader.get_raw_u8_or_np(f"{ep}.w2_weight")
                w2_s = reader.get_raw_u8_or_np(f"{ep}.w2_weight_scale")
                w2_amax = reader.get_f32(f"{ep}.w2_weight_amax")
                w2_den = float(reader.get_f32(f"{ep}.w2_weight_outer_scale_denominator").reshape(-1)[0])

                packed_layer = np.empty((cfg.n_routed_experts, slot_rows, slot_cols), dtype=np.int32)
                gids = []
                for e in range(cfg.n_routed_experts):
                    w13_outer = float(w13_amax[e]) / w13_den if w13_den != 0.0 else 1.0
                    w2_outer = float(w2_amax[e]) / w2_den if w2_den != 0.0 else 1.0
                    packed_layer[e] = pack_inkling2_expert_nvfp4(
                        w13_p[e], w13_s[e], w13_outer, w2_p[e], w2_s[e], w2_outer, layout
                    )
                    gids.append(pool.global_id(local_i, e))
                pool.populate_batch(gids, packed_layer)
                if (local_i + 1) % 5 == 0 or local_i == len(nvfp4_layers) - 1:
                    print(f"[siphon/torch]   packed Inkling-2-Mini NVFP4 experts {local_i+1}/{len(nvfp4_layers)}", flush=True)

        if mxfp8_pool is not None and mx_layout is not None and not mxfp8_pool.warm_booted:
            mx_rows, mx_cols = mx_layout["slot_shape"]
            for local_i, ip in enumerate(mxfp8_layers):
                ep = f"model.llm.layers.{ip}.mlp.experts"
                w13_w = reader.get_raw_u8_or_np(f"{ep}.w13_weight")
                w13_s = reader.get_raw_u8_or_np(f"{ep}.w13_weight_scale")
                w2_w = reader.get_raw_u8_or_np(f"{ep}.w2_weight")
                w2_s = reader.get_raw_u8_or_np(f"{ep}.w2_weight_scale")

                packed_layer = np.empty((cfg.n_routed_experts, mx_rows, mx_cols), dtype=np.int32)
                gids = []
                for e in range(cfg.n_routed_experts):
                    packed_layer[e] = pack_inkling2_expert_mxfp8(
                        w13_w[e], w13_s[e], w2_w[e], w2_s[e], mx_layout
                    )
                    gids.append(mxfp8_pool.global_id(local_i, e))
                mxfp8_pool.populate_batch(gids, packed_layer)
            print(f"[siphon/torch]   packed Inkling-2-Mini MXFP8 experts {len(mxfp8_layers)}/{len(mxfp8_layers)}", flush=True)

        warm_ids = [
            pool.global_id(layer_expert_route[ip][1], e)
            for ip in range(cfg.core_start, cfg.core_end)
            if layer_expert_route[ip][0] == "nvfp4"
            for e in range(cfg.n_routed_experts)
        ]
        pool.finalize_loading(warm_priority_ids=warm_ids)
        if mxfp8_pool is not None:
            mxfp8_pool.finalize_loading()
        reader.close()
        sync_device(dev)
        mx_info = (
            f", MXFP8 backend={mxfp8_pool.backend_name} [{mxfp8_pool.hbm_slots}/{mxfp8_pool.total_experts} HBM]"
            if mxfp8_pool is not None
            else ""
        )
        print(
            f"[siphon/torch] Inkling-2-Mini ready in {time.perf_counter()-t0:.1f}s "
            f"(NVFP4 backend={pool.backend_name} [{pool.hbm_slots}/{pool.total_experts} HBM]{mx_info})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_w=embed_w,
            embed_norm_w=embed_norm_w,
            unembed_w=unembed_w,
            final_norm_w=final_norm_w,
            attn_res_attn_q=attn_res_attn_q,
            attn_res_mlp_q=attn_res_mlp_q,
            attn_res_out_q=attn_res_out_q,
            cross_pass_msg_q=cross_pass_msg_q,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            mxfp8_pool=mxfp8_pool,
            mxfp8_layout=mx_layout,
            layer_expert_route=layer_expert_route,
            device=dev,
        )
