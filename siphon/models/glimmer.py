"""Meta Muse-Glimmer 1.5 30B (glimmer) in PyTorch + TorchTPU + google/tpu-sync.

Implements Meta Muse-Glimmer 1.5 30B (52-layer dense 30B transformer) on a single 16 GiB TPU v5e-1:
  - D=6656, I=19968, 32 Q heads / 2 KV heads (head_dim=128)
  - Hybrid SWA-2048 (interleaved RoPE, base=500000) + Full Attention (NoPE)
  - Per-head Q/K RMSNorm (eps=1e-5), sigmoid `attn_gate`, post-attn & post-FFN RMSNorm (eps=1e-8)
  - Final logit scale + logit softcap 20.0
  - Dense 30B SwiGLU FFN (~11 GB in INT4-g64) sliced into 6 equal slabs per layer (312 slabs total)
    and streamed between TPU HBM and tpu-sync Host DRAM via TpuSyncExpertPool!
"""

from __future__ import annotations

from dataclasses import dataclass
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
    int8_linear,
    pack_int4_g64_colmajor_matrix,
    pack_pair_int4_g64_prequant,
    pair_int4_g64_layout,
)
from siphon.parity import record_layer
from siphon.tpu_sync_pool import (
    TpuSyncExpertPool,
    build_interleaved_slab_schedule,
    get_device,
    sync_device,
)


@dataclass
class GlimmerConfig:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    vocab_size: int = 202048
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    rms_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    rope_base: float = 500000.0
    logit_softcap: float = 20.0
    logit_scale: float = 1.0
    eos_token_id: int = 200001
    eot_token_id: int = 200008
    sw_pattern: Tuple[int, ...] = tuple(1 if (i + 1) % 4 != 0 else 0 for i in range(52))
    ffn_slices: int = 6  # 19968 / 6 = 3328 (divisible by 64!)

    @classmethod
    def from_gguf(cls, reader: GgufModelReader) -> "GlimmerConfig":
        m = reader.meta
        arch = reader.arch or "glimmer"
        def g(k: str, default):
            return m.get(f"{arch}.{k}", m.get(k, default))

        n_layers = int(g("block_count", 52))
        n_embd = int(g("embedding_length", 6656))
        n_ff = int(g("feed_forward_length", 19968))
        n_head = int(g("attention.head_count", 32))
        n_kv = int(g("attention.head_count_kv", 2))
        hd = int(g("attention.key_length", 128))
        sw = int(g("attention.sliding_window", 2048))
        rms_eps = float(g("attention.layer_norm_rms_epsilon", 1e-5))
        rope_base = float(g("rope.freq_base", 500000.0))
        softcap = float(g("final_logit_softcapping", 20.0))
        lscale = float(g("logit_scale", 1.0))
        vocab = int(reader.tensors["token_embd.weight"].dims[1])
        eos = int(m.get("tokenizer.ggml.eos_token_id", 200001))
        eot = int(m.get("tokenizer.ggml.eot_token_id", 200008))

        raw_sw = g("attention.sliding_window_pattern", None)
        if raw_sw is not None and len(raw_sw) == n_layers:
            sw_pat = tuple(int(x) for x in raw_sw)
        else:
            # Default Glimmer pattern: 3 local + 1 global
            sw_pat = tuple(1 if (i + 1) % 4 != 0 else 0 for i in range(n_layers))

        # Pick ffn_slices dividing n_ff evenly with slice_i % 64 == 0
        ffn_slices = 6
        for cand in (6, 4, 8, 2, 1):
            if n_ff % cand == 0 and (n_ff // cand) % 64 == 0:
                ffn_slices = cand
                break

        return cls(
            hidden_size=n_embd,
            intermediate_size=n_ff,
            num_hidden_layers=n_layers,
            vocab_size=vocab,
            num_attention_heads=n_head,
            num_key_value_heads=n_kv,
            head_dim=hd,
            sliding_window=sw,
            rms_eps=rms_eps,
            post_norm_eps=1e-8,
            rope_base=rope_base,
            logit_softcap=softcap,
            logit_scale=lscale,
            eos_token_id=eos,
            eot_token_id=eot,
            sw_pattern=sw_pat,
            ffn_slices=ffn_slices,
        )


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * w.to(torch.float32)


def _apply_interleaved_rope(x: torch.Tensor, positions: torch.Tensor, rope_base: float) -> torch.Tensor:
    """Interleaved (even/odd pair) RoPE matching glimmer_kernels.cuh."""
    D = x.shape[-1]
    idx = torch.arange(0, D, 2, dtype=torch.float32, device=x.device)
    freqs = 1.0 / (rope_base ** (idx / float(D)))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)  # [T, D//2]
    cos = torch.cos(angles).unsqueeze(1)  # [T, 1, D//2]
    sin = torch.sin(angles).unsqueeze(1)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack([out0, out1], dim=-1).reshape_as(x)


class _Int8Linear(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class GlimmerLayerTrunk(nn.Module):
    def __init__(
        self,
        is_swa: bool,
        attn_norm: torch.Tensor,
        post_attn_norm: torch.Tensor,
        ffn_norm: torch.Tensor,
        post_ffw_norm: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        wq: Optional[_Int8Linear] = None,
        wk: Optional[_Int8Linear] = None,
        wv: Optional[_Int8Linear] = None,
        wgate: Optional[_Int8Linear] = None,
        wo: Optional[_Int8Linear] = None,
        wqkvg_p_cm: Optional[torch.Tensor] = None,
        wqkvg_s_cm: Optional[torch.Tensor] = None,
        wo_p_cm: Optional[torch.Tensor] = None,
        wo_s_cm: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.is_swa = is_swa
        self.register_buffer("attn_norm", attn_norm, persistent=False)
        self.register_buffer("post_attn_norm", post_attn_norm, persistent=False)
        self.register_buffer("ffn_norm", ffn_norm, persistent=False)
        self.register_buffer("post_ffw_norm", post_ffw_norm, persistent=False)
        self.register_buffer("q_norm", q_norm, persistent=False)
        self.register_buffer("k_norm", k_norm, persistent=False)
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wgate = wgate
        self.wo = wo
        if wqkvg_p_cm is not None and wqkvg_s_cm is not None:
            self.register_buffer("wqkvg_p_cm", wqkvg_p_cm, persistent=False)
            self.register_buffer("wqkvg_s_cm", wqkvg_s_cm, persistent=False)
        else:
            self.wqkvg_p_cm = None
            self.wqkvg_s_cm = None
        if wo_p_cm is not None and wo_s_cm is not None:
            self.register_buffer("wo_p_cm", wo_p_cm, persistent=False)
            self.register_buffer("wo_s_cm", wo_s_cm, persistent=False)
        else:
            self.wo_p_cm = None
            self.wo_s_cm = None


@dataclass
class GlimmerCache:
    max_ctx: int
    kv_k: List[torch.Tensor]
    kv_v: List[torch.Tensor]
    slot_ids_swa: torch.Tensor
    slot_ids_full: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: GlimmerConfig, max_ctx: int = 4096, device: Optional[torch.device] = None) -> "GlimmerCache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        kv_k, kv_v = [], []
        for il in range(cfg.num_hidden_layers):
            cap = cfg.sliding_window if cfg.sw_pattern[il] != 0 else max_ctx
            kv_k.append(torch.zeros((cap, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev))
            kv_v.append(torch.zeros((cap, cfg.num_key_value_heads, cfg.head_dim), dtype=kv_dtype, device=dev))
        return cls(
            max_ctx=max_ctx,
            kv_k=kv_k,
            kv_v=kv_v,
            slot_ids_swa=torch.arange(cfg.sliding_window, dtype=torch.long, device=dev),
            slot_ids_full=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


class GlimmerModel(nn.Module):
    """Meta Muse-Glimmer 1.5 30B with tpu-sync tiered dense FFN slices on TorchTPU."""

    def __init__(
        self,
        cfg: GlimmerConfig,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        output_norm: torch.Tensor,
        lm_head: Optional[_Int8Linear],
        layers: List[GlimmerLayerTrunk],
        expert_pool: TpuSyncExpertPool,
        slice_layout: dict,
        lm_head_cm: Optional[torch.Tensor] = None,
        lm_head_i4_p_cm: Optional[torch.Tensor] = None,
        lm_head_i4_s_cm: Optional[torch.Tensor] = None,
        slab_schedule: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device if device is not None else output_norm.device
        self.embed_on_cpu = embed_q.device.type == "cpu" and self.device.type != "cpu"
        if self.embed_on_cpu:
            # Keep 1.25 GiB INT8 embedding table on host CPU to free TPU HBM for FFN slabs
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
        self.slice_layout = slice_layout
        self.slab_schedule = slab_schedule

    def create_cache(self, max_ctx: int = 4096) -> GlimmerCache:
        return GlimmerCache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: GlimmerCache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        id_list = [int(t) for t in token_ids]
        T = len(id_list)
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg
        D = cfg.hidden_size
        n_head, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = n_head // n_kv
        slice_i = cfg.intermediate_size // cfg.ffn_slices
        lay = self.slice_layout
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        if self.embed_on_cpu:
            ids_cpu = torch.tensor(id_list, dtype=torch.long)
            res_cpu = self._embed_q_cpu[ids_cpu].to(torch.float32) * self._embed_scale_cpu[ids_cpu].unsqueeze(-1)
            res = res_cpu.to(device=self.device, dtype=torch.float32)
        else:
            ids = torch.tensor(id_list, dtype=torch.long, device=self.device)
            res = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        # Glimmer applies weightless RMSNorm to token embeddings (glimmer_engine.cu: rms_norm=true)
        res = res * torch.rsqrt(torch.mean(res * res, dim=-1, keepdim=True) + cfg.rms_eps)
        record_layer("embed", res)

        from siphon.kernels import (
            eval_int4_g64_dense_slabs_fast,
            glimmer_attn_post_ffn_prep_fast,
            glimmer_attn_qkv_rope_fast,
            glimmer_decode_attn_fast,
            glimmer_decode_ffn_fast,
            glimmer_decode_layer_fast,
            glimmer_ffn_post_fast,
            glimmer_prefill_attn_cm_fast,
            is_fast_mode,
            pallas_int4_g64_colmajor_linear_fast,
            pallas_int8_colmajor_gemv_fast,
            sdpa_gqa_cached_fast,
        )

        use_fast_slabs = is_fast_mode() and self.device.type == "tpu"
        sched = self.slab_schedule if use_fast_slabs else None
        use_pallas_cm_attn = use_fast_slabs and self.layers[0].wqkvg_p_cm is not None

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
                layer: GlimmerLayerTrunk = self.layers[il]
                k_cache, v_cache = cache.kv_k[il], cache.kv_v[il]
                slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
                is_stream = il in stream_pos
                p_hits = pinned_per_layer[il]
                if p_hits > 0:
                    self.expert_pool.record_pinned_hits(p_hits)

                if T == 1 and not is_stream:
                    # Permanently HBM-resident layer: single-graph fused whole-layer decode!
                    out_res = glimmer_decode_layer_fast(
                        res, layer, k_cache, v_cache, positions, slot_ids,
                        self.expert_pool.hbm_pool, layer_slots_t[il], lay, cfg,
                    )
                    assert out_res is not None
                    res = out_res
                elif T == 1:
                    # Ring-buffered streaming layer: Attention overlaps DMA, await, prefetch next!
                    res_mid, h_ffn = glimmer_decode_attn_fast(
                        res, layer, k_cache, v_cache, positions, slot_ids, cfg
                    )
                    if pending_pf is not None:
                        self.expert_pool.await_prefetch(pending_pf)
                        pending_pf = None
                    k_idx = stream_pos[il]
                    if k_idx + 1 < len(stream_layers):
                        if ring_size < 3 and k_idx >= 1:
                            sync_device(self.device)
                        nxt_il = stream_layers[k_idx + 1]
                        pending_pf = self.expert_pool.prefetch_direct_async(
                            stream_gids[nxt_il], stream_dst_slots[nxt_il]
                        )
                    out_res = glimmer_decode_ffn_fast(
                        res_mid, h_ffn, layer, self.expert_pool.hbm_pool, layer_slots_t[il], lay, cfg
                    )
                    assert out_res is not None
                    res = out_res
                else:
                    res, h_ffn = glimmer_prefill_attn_cm_fast(
                        res, layer, k_cache, v_cache, positions, slot_ids, cfg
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
                        self.expert_pool.hbm_pool, layer_slots_t[il], h_ffn, lay, activation="silu", batch_size=6
                    )
                    res = glimmer_ffn_post_fast(res, ffn_acc, layer, post_eps=cfg.post_norm_eps)
                    if (il + 1) % 8 == 0:
                        sync_device(self.device)
                record_layer(f"layer.{il:02d}", res)
        else:
            pending_pf = None
            recent_gids: List[List[int]] = []
            for il in range(cfg.num_hidden_layers):
                layer: GlimmerLayerTrunk = self.layers[il]
                if use_fast_slabs:
                    q, k, v_raw, gate_a = glimmer_attn_qkv_rope_fast(
                        res,
                        layer,
                        positions,
                        n_head=n_head,
                        n_kv=n_kv,
                        hd=hd,
                        rope_base=cfg.rope_base,
                        eps=cfg.rms_eps,
                    )
                else:
                    h = _rms_norm(res, layer.attn_norm, cfg.rms_eps)
                    q_raw = layer.wq(h).reshape(T, n_head, hd)
                    k_raw = layer.wk(h).reshape(T, n_kv, hd)
                    v_raw = layer.wv(h).reshape(T, n_kv, hd)
                    gate_a = layer.wgate(h)  # [T, n_head * hd]
                    q = _rms_norm(q_raw, layer.q_norm.reshape(1, 1, hd), cfg.rms_eps)
                    k = _rms_norm(k_raw, layer.k_norm.reshape(1, 1, hd), cfg.rms_eps)
                    if layer.is_swa:
                        q = _apply_interleaved_rope(q, positions, cfg.rope_base)
                        k = _apply_interleaved_rope(k, positions, cfg.rope_base)

                k_cache, v_cache = cache.kv_k[il], cache.kv_v[il]
                cap = k_cache.shape[0]
                slot_ids = cache.slot_ids_swa if layer.is_swa else cache.slot_ids_full
                if layer.is_swa:
                    slots = positions % cap
                    k_cache[slots] = k.to(k_cache.dtype)
                    v_cache[slots] = v_raw.to(v_cache.dtype)
                else:
                    k_cache[positions] = k.to(k_cache.dtype)
                    v_cache[positions] = v_raw.to(v_cache.dtype)

                if use_fast_slabs:
                    attn_out = sdpa_gqa_cached_fast(
                        q, k_cache, v_cache, positions, slot_ids, is_swa=layer.is_swa, scale=1.0 / math.sqrt(hd)
                    )
                    res, h_ffn = glimmer_attn_post_ffn_prep_fast(
                        res, attn_out, gate_a, layer, post_eps=cfg.post_norm_eps, rms_eps=cfg.rms_eps
                    )
                else:
                    if layer.is_swa:
                        dist = (positions.unsqueeze(1) - slot_ids.unsqueeze(0)) % cap
                        key_pos = positions.unsqueeze(1) - dist
                        mask = (key_pos >= 0) & (dist < cap)
                    else:
                        mask = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)
                    q_g = q.reshape(T, n_kv, n_rep, hd)
                    scores = bf16_einsum_f32("tgrd,sgd->tgrs", q_g, k_cache).reshape(T, n_head, cap) / math.sqrt(hd)
                    scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, -1e30))
                    probs = torch.softmax(scores, dim=-1)
                    attn_out = bf16_einsum_f32(
                        "tgrs,sgd->tgrd",
                        probs.reshape(T, n_kv, n_rep, cap),
                        v_cache,
                    ).reshape(T, n_head * hd)
                    attn_out = attn_out * torch.sigmoid(gate_a)
                    branch = layer.wo(attn_out)
                    res = res + _rms_norm(branch, layer.post_attn_norm, cfg.post_norm_eps)
                    h_ffn = _rms_norm(res, layer.ffn_norm, cfg.rms_eps)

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
                        activation="silu",
                        batch_size=6,
                    )
                    res = glimmer_ffn_post_fast(res, ffn_acc, layer, post_eps=cfg.post_norm_eps)
                else:
                    ffn_acc = torch.zeros((T, D), dtype=torch.float32, device=self.device)
                    for sid in hbm_slots:
                        blob = fetch_single_blob(self.expert_pool.hbm_pool, sid)
                        w_gu, w_dn, _ = dequant_pair_int4_g64_blobs(blob, lay)
                        gu = bf16_matmul_f32(h_ffn, w_gu.t())
                        act = F.silu(gu[:, :slice_i]) * gu[:, slice_i:]
                        ffn_acc = ffn_acc + bf16_matmul_f32(act, w_dn.t())
                        del blob, w_gu, w_dn, gu, act
                    if self.device.type == "tpu":
                        sync_device(self.device)
                    res = res + _rms_norm(ffn_acc, layer.post_ffw_norm, cfg.post_norm_eps)
                record_layer(f"layer.{il:02d}", res)

        cache.seq_len += vlen
        res_sel = res[vlen - 1 : vlen] if return_last_only else res[:vlen]
        h_fin = _rms_norm(res_sel, self.output_norm, cfg.rms_eps)
        if use_fast_slabs and self.lm_head_i4_p_cm is not None and self.lm_head_i4_s_cm is not None:
            raw_logits = pallas_int4_g64_colmajor_linear_fast(
                h_fin, self.lm_head_i4_p_cm, self.lm_head_i4_s_cm, cfg.vocab_size, cfg.hidden_size
            )
            assert raw_logits is not None
        elif use_fast_slabs and self.lm_head_cm is not None:
            if int(h_fin.shape[0]) == 1:
                pal = pallas_int8_colmajor_gemv_fast(h_fin, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                raw_logits = pal if pal is not None else (bf16_matmul_f32(h_fin, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32))
            else:
                raw_logits = bf16_matmul_f32(h_fin, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        else:
            raw_logits = self.lm_head(h_fin)
        logits = raw_logits * cfg.logit_scale
        if cfg.logit_softcap > 0.0:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        return logits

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
    ) -> "GlimmerModel":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        reader = GgufModelReader(gguf_path)
        cfg = GlimmerConfig.from_gguf(reader)
        from siphon.kernels import is_fast_mode

        slice_i = cfg.intermediate_size // cfg.ffn_slices
        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(2 * slice_i, cfg.hidden_size, cfg.hidden_size, slice_i)
        layout = pair_int4_g64_layout(2 * slice_i, cfg.hidden_size, cfg.hidden_size, slice_i, colmajor=use_cm)
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_slots = cfg.num_hidden_layers * cfg.ffn_slices
        hbm_slots = max(cfg.ffn_slices, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading Muse-Glimmer 1.5 30B from {gguf_path} on {dev} "
            f"(FFN slab={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_slots)} / {total_slots} slabs)"
        )

        def load_i8(name: str) -> _Int8Linear:
            q, s = reader.get_int8(name)
            return _Int8Linear(
                torch.from_numpy(q).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        q_dim = cfg.num_attention_heads * cfg.head_dim
        use_pallas_i4_trunk = (
            use_cm
            and (cfg.hidden_size % 128 == 0)
            and (q_dim % 128 == 0)
        )

        emb_q, emb_s = reader.get_int8("token_embd.weight")
        if use_pallas_i4_trunk:
            # Keep 1.25 GiB embedding table on CPU (13 KB/step lookup) to free TPU HBM for FFN slabs!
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
        if use_pallas_i4_trunk:
            lm_p_np, lm_s_np = reader.get_int4_g64(lm_name)
            p_cm_np, s_cm_np, _ = pack_int4_g64_colmajor_matrix(
                lm_p_np, lm_s_np, cfg.vocab_size, cfg.hidden_size, pad_out_mult=2048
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

        layers: List[GlimmerLayerTrunk] = []
        for il in range(cfg.num_hidden_layers):
            p = f"blk.{il}"
            if use_pallas_i4_trunk:
                qp, qs = reader.get_int4_g64(f"{p}.attn_q.weight")
                kp, ks = reader.get_int4_g64(f"{p}.attn_k.weight")
                vp, vs = reader.get_int4_g64(f"{p}.attn_v.weight")
                gp, gs = reader.get_int4_g64(f"{p}.attn_gate.weight")
                qkvg_p = np.concatenate([qp, kp, vp, gp], axis=0)
                qkvg_s = np.concatenate([qs, ks, vs, gs], axis=0)
                wqkvg_p_np, wqkvg_s_np, _ = pack_int4_g64_colmajor_matrix(
                    qkvg_p, qkvg_s, int(qkvg_p.shape[0]), cfg.hidden_size, pad_out_mult=128
                )
                del qp, qs, kp, ks, vp, vs, gp, gs, qkvg_p, qkvg_s
                op, os_ = reader.get_int4_g64(f"{p}.attn_output.weight")
                wo_p_np, wo_s_np, _ = pack_int4_g64_colmajor_matrix(
                    op, os_, cfg.hidden_size, q_dim, pad_out_mult=128
                )
                del op, os_
                layers.append(
                    GlimmerLayerTrunk(
                        is_swa=(cfg.sw_pattern[il] != 0),
                        attn_norm=load_f32(f"{p}.attn_norm.weight"),
                        post_attn_norm=load_f32(f"{p}.post_attention_norm.weight"),
                        ffn_norm=load_f32(f"{p}.ffn_norm.weight"),
                        post_ffw_norm=load_f32(f"{p}.post_ffw_norm.weight"),
                        q_norm=load_f32(f"{p}.attn_q_norm.weight"),
                        k_norm=load_f32(f"{p}.attn_k_norm.weight"),
                        wqkvg_p_cm=torch.from_numpy(wqkvg_p_np).to(device=dev, dtype=torch.int32),
                        wqkvg_s_cm=torch.from_numpy(wqkvg_s_np).to(device=dev, dtype=torch.int32),
                        wo_p_cm=torch.from_numpy(wo_p_np).to(device=dev, dtype=torch.int32),
                        wo_s_cm=torch.from_numpy(wo_s_np).to(device=dev, dtype=torch.int32),
                    )
                )
                del wqkvg_p_np, wqkvg_s_np, wo_p_np, wo_s_np
            else:
                layers.append(
                    GlimmerLayerTrunk(
                        is_swa=(cfg.sw_pattern[il] != 0),
                        attn_norm=load_f32(f"{p}.attn_norm.weight"),
                        post_attn_norm=load_f32(f"{p}.post_attention_norm.weight"),
                        ffn_norm=load_f32(f"{p}.ffn_norm.weight"),
                        post_ffw_norm=load_f32(f"{p}.post_ffw_norm.weight"),
                        q_norm=load_f32(f"{p}.attn_q_norm.weight"),
                        k_norm=load_f32(f"{p}.attn_k_norm.weight"),
                        wq=load_i8(f"{p}.attn_q.weight"),
                        wk=load_i8(f"{p}.attn_k.weight"),
                        wv=load_i8(f"{p}.attn_v.weight"),
                        wgate=load_i8(f"{p}.attn_gate.weight"),
                        wo=load_i8(f"{p}.attn_output.weight"),
                    )
                )
            if (il + 1) % 13 == 0:
                print(f"[siphon/torch]   loaded Glimmer attention layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        slab_name = "glimmer_ffn_cm.slab" if use_cm else "glimmer_ffn.slab"
        slab_path = Path(cache_dir) / slab_name if cache_dir else None
        pool = TpuSyncExpertPool(
            num_layers=cfg.num_hidden_layers,
            num_experts_per_layer=cfg.ffn_slices,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid=f"glimmer_{'cm_' if use_cm else ''}{Path(gguf_path).stem[:20]}",
            ssd_slab_path=slab_path,
            eviction_policy="mru",
            device=dev,
        )

        if not pool.warm_booted:
            from siphon.quant import quantize_int4_g64_np
            for il in range(cfg.num_hidden_layers):
                p = f"blk.{il}"
                # Dequantize gate/up/down via 24-core OpenMP and slice along intermediate dim!
                g_f32 = reader.get_f32(f"{p}.ffn_gate.weight")  # [I, D]
                u_f32 = reader.get_f32(f"{p}.ffn_up.weight")    # [I, D]
                d_f32 = reader.get_f32(f"{p}.ffn_down.weight")  # [D, I]
                packed_layer = np.empty((cfg.ffn_slices, slot_rows, slot_cols), dtype=np.int32)
                for s_idx in range(cfg.ffn_slices):
                    i0, i1 = s_idx * slice_i, (s_idx + 1) * slice_i
                    gu_s = np.concatenate([g_f32[i0:i1], u_f32[i0:i1]], axis=0)
                    dn_s = np.ascontiguousarray(d_f32[:, i0:i1])
                    gp, gs = quantize_int4_g64_np(gu_s)
                    dp, ds = quantize_int4_g64_np(dn_s)
                    packed_layer[s_idx] = pack_pair_int4_g64_prequant(gp, gs, dp, ds, layout)
                pool.populate_batch(
                    [pool.global_id(il, s_idx) for s_idx in range(cfg.ffn_slices)],
                    packed_layer,
                )
                del g_f32, u_f32, d_f32, packed_layer
                if (il + 1) % 13 == 0 or il == cfg.num_hidden_layers - 1:
                    print(f"[siphon/torch]   packed Glimmer FFN slabs layer {il+1}/{cfg.num_hidden_layers}", flush=True)

        slab_sched = (
            build_interleaved_slab_schedule(cfg.num_hidden_layers, cfg.ffn_slices, pool.hbm_slots, dev)
            if use_pallas_i4_trunk
            else None
        )
        pool.finalize_loading(
            warm_priority_ids=slab_sched["warm_priority_ids"] if slab_sched is not None else None
        )
        reader.close()
        sync_device(dev)
        sched_msg = (
            f"all {total_slots} slabs pinned"
            if (slab_sched and slab_sched["all_pinned"])
            else (
                f"{slab_sched['total_stream_slabs']} streamed slabs (buf_k={slab_sched['buf_k']}, R={slab_sched['ring_size']}) "
                f"across {len(slab_sched['stream_layers'])} layers"
                if slab_sched
                else "MRU"
            )
        )
        print(
            f"[siphon/torch] Muse-Glimmer 1.5 30B ready in {time.perf_counter()-t0:.1f}s "
            f"(backend={pool.backend_name}, schedule={sched_msg})"
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            output_norm=output_norm,
            lm_head=lm_head,
            layers=layers,
            expert_pool=pool,
            slice_layout=layout,
            lm_head_cm=lm_head_cm,
            lm_head_i4_p_cm=lm_head_i4_p_cm,
            lm_head_i4_s_cm=lm_head_i4_s_cm,
            slab_schedule=slab_sched,
            device=dev,
        )
