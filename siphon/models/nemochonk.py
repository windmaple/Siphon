"""Mistral 5 NemoChonk Nano (95B-A7B) inference model in PyTorch + TorchTPU + google/tpu-sync.

Implements the exact NemoChonk architecture on TorchTPU (`device="tpu"`):
  - 72 sublayers fused into 40 blocks via `hybrid_layer_pattern`:
      32x Gated Delta Product (GDP, num_householder=3, 24 heads, dk=128, dv=64)
      8x  DSA NoPE MQA (16 Q / 1 KV, hd=256, optional top-2048 Lightning Indexer)
      4x  Dense ClampedReLU2(16.0) FFN (`-`)
      28x Latent Shortcut MXFP4 MoE (`E`, 512 experts, top-10, latent=768, inter=4096,
          routed_scale=3.16, 1 shared expert)
  - 3-stream Wide Residual (`R=3`, `max_forget=0.1`)
  - Native OCP MXFP4 (FP4 E2M1 + UE8M0 group-32 scales) stored in 3-tier TpuSyncExpertPool
    (Tier 1 TPU HBM <-> Tier 2 tpu-sync-torch Host DRAM <-> Tier 3 SSD slab)
  - Built-in Tekken v15 tokenizer loader for `tekken.json`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siphon.quant import (
    E4M3_TABLE_NP,
    UE8M0_TABLE_NP,
    bf16_einsum_f32,
    can_use_colmajor_pair,
    dequant_pair_mxfp4_blobs,
    int8_linear,
    pack_pair_mxfp4,
    pair_mxfp4_layout,
    quantize_int8_rowwise_np,
)
from siphon.safetensors_io import SafetensorsModelReader
from siphon.parity import record_layer
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device, sync_device


# ---------------------------------------------------------------------------
# Tekken v15 tokenizer (tekken.json)
# ---------------------------------------------------------------------------

class TekkenEncoding:
    def __init__(self, ids: List[int]):
        self.ids = ids


class TekkenTokenizer:
    """Minimal exact Tekken v15 BPE tokenizer reading Mistral `tekken.json`."""

    ID_BOS = 1
    ID_EOS = 2
    ID_INST = 3
    ID_INST_END = 4
    ID_SYS = 17
    ID_SYS_END = 18
    ID_THINK = 34
    ID_THINK_END = 35

    def __init__(self, tekken_path: Path):
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.id_to_bytes: List[bytes] = [b""] * self.vocab_size
        self.special_to_id: Dict[str, int] = {}
        self.bytes_to_rank: Dict[bytes, int] = {}

        for sp in data.get("special_tokens", []):
            rank = int(sp["rank"])
            tok_str = sp.get("token_str", "")
            if 0 <= rank < self.vocab_size:
                self.id_to_bytes[rank] = tok_str.encode("utf-8")
                if tok_str:
                    self.special_to_id[tok_str] = rank

        vocab_limit = self.vocab_size - self.num_special
        for item in data.get("vocab", []):
            rank = int(item["rank"])
            if rank >= vocab_limit:
                continue
            raw = base64.b64decode(item["token_bytes"])
            tid = rank + self.num_special
            if tid < self.vocab_size:
                self.id_to_bytes[tid] = raw
                if raw not in self.bytes_to_rank:
                    self.bytes_to_rank[raw] = rank

        # Ensure standard control tokens are mapped even if not listed
        defaults = {
            "<s>": self.ID_BOS,
            "</s>": self.ID_EOS,
            "[INST]": self.ID_INST,
            "[/INST]": self.ID_INST_END,
            "[SYSTEM_PROMPT]": self.ID_SYS,
            "[/SYSTEM_PROMPT]": self.ID_SYS_END,
            "[THINK]": self.ID_THINK,
            "[/THINK]": self.ID_THINK_END,
        }
        for k, v in defaults.items():
            self.special_to_id.setdefault(k, v)
        self._special_sorted = sorted(self.special_to_id.keys(), key=len, reverse=True)

    def token_to_id(self, tok: str) -> Optional[int]:
        if tok in self.special_to_id:
            return self.special_to_id[tok]
        b = tok.encode("utf-8")
        r = self.bytes_to_rank.get(b)
        return (r + self.num_special) if r is not None else None

    def _bpe_encode_bytes(self, data: bytes) -> List[int]:
        if not data:
            return []
        parts = [bytes([b]) for b in data]
        while len(parts) >= 2:
            best_rank = 1 << 30
            best_i = -1
            for i in range(len(parts) - 1):
                r = self.bytes_to_rank.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            parts[best_i] = parts[best_i] + parts[best_i + 1]
            del parts[best_i + 1]
        out: List[int] = []
        for p in parts:
            r = self.bytes_to_rank.get(p)
            if r is not None:
                out.append(r + self.num_special)
            else:
                for b in p:
                    out.append(self.bytes_to_rank.get(bytes([b]), b) + self.num_special)
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> TekkenEncoding:
        ids: List[int] = []
        i = 0
        n = len(text)
        buf_start = 0
        while i < n:
            matched = None
            for sp in self._special_sorted:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                if i > buf_start:
                    ids.extend(self._bpe_encode_bytes(text[buf_start:i].encode("utf-8")))
                ids.append(self.special_to_id[matched])
                i += len(matched)
                buf_start = i
            else:
                i += 1
        if buf_start < n:
            ids.extend(self._bpe_encode_bytes(text[buf_start:].encode("utf-8")))
        return TekkenEncoding(ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        chunks: List[bytes] = []
        for tid in ids:
            t = int(tid)
            if t < 0 or t >= self.vocab_size:
                continue
            if skip_special_tokens and t < self.num_special:
                continue
            chunks.append(self.id_to_bytes[t])
        return b"".join(chunks).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class BlockSpec:
    block_idx: int
    mixer_sublayer: int
    ffn_sublayer: int
    mixer: str          # "gdp" or "dsa"
    ffn: str            # "none", "dense", or "moe"
    gdp_idx: int = -1
    dsa_idx: int = -1
    moe_idx: int = -1


@dataclass
class NemoChonkConfig:
    dim: int = 3072
    n_sublayers: int = 72
    hidden_dim: int = 12288
    vocab_size: int = 262144
    norm_eps: float = 1e-5
    n_heads: int = 16
    n_kv_heads: int = 1
    head_dim: int = 256
    dsa_topk: int = 2048
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_norm_eps: float = 1e-6
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel: int = 4
    gdp_num_householder: int = 3
    has_gdp_decay_lower_bound: bool = False
    gdp_decay_lower_bound: float = -1e30
    num_residuals: int = 3
    wide_max_forget: float = 0.1
    num_experts: int = 512
    num_experts_per_tok: int = 10
    routed_scale: float = 3.16
    expert_hidden_dim: int = 4096
    expert_latent_dim: int = 768
    router_bias_in_score_space: bool = True
    clamp_scale: float = 16.0
    hybrid_layer_pattern: str = ""
    blocks: List[BlockSpec] = field(default_factory=list)
    num_gdp_layers: int = 0
    num_dsa_layers: int = 0
    num_moe_layers: int = 0
    num_dense_layers: int = 0

    @classmethod
    def from_params_json(cls, path: Path) -> "NemoChonkConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        dsa = d.get("dsa", {})
        moe = d.get("moe", {})
        gdp = d.get("gdp", {})
        decay = gdp.get("decay", {})
        wr = d.get("residual", {}).get("wide_residual", {})
        ret = wr.get("retention", {})
        pattern = str(d["hybrid_layer_pattern"])

        blocks: List[BlockSpec] = []
        n_gdp = n_dsa = n_moe = n_dense = 0
        for i, ch in enumerate(pattern):
            if ch in ("M", "*"):
                b = BlockSpec(
                    block_idx=len(blocks),
                    mixer_sublayer=i,
                    ffn_sublayer=-1,
                    mixer="gdp" if ch == "M" else "dsa",
                    ffn="none",
                )
                if ch == "M":
                    b.gdp_idx = n_gdp
                    n_gdp += 1
                else:
                    b.dsa_idx = n_dsa
                    n_dsa += 1
                blocks.append(b)
            elif ch == "-":
                blocks[-1].ffn = "dense"
                blocks[-1].ffn_sublayer = i
                n_dense += 1
            elif ch == "E":
                blocks[-1].ffn = "moe"
                blocks[-1].ffn_sublayer = blocks[-1].mixer_sublayer
                blocks[-1].moe_idx = n_moe
                n_moe += 1

        lb_val = decay.get("lower_bound")
        has_lb = lb_val is not None
        return cls(
            dim=int(d.get("dim", 3072)),
            n_sublayers=int(d.get("n_layers", 72)),
            hidden_dim=int(d.get("hidden_dim", 12288)),
            vocab_size=int(d.get("vocab_size", 262144)),
            norm_eps=float(d.get("norm_eps", 1e-5)),
            n_heads=int(d.get("n_heads", 16)),
            n_kv_heads=int(d.get("n_kv_heads", 1)),
            head_dim=int(d.get("head_dim", 256)),
            dsa_topk=int(dsa.get("topk", 2048)),
            dsa_n_heads=int(dsa.get("n_heads", 4)),
            dsa_head_dim=int(dsa.get("head_dim", 128)),
            dsa_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            gdp_n_qk_heads=int(gdp.get("n_qk_heads", 24)),
            gdp_n_v_heads=int(gdp.get("n_v_heads", 24)),
            gdp_qk_head_dim=int(gdp.get("qk_head_dim", 128)),
            gdp_v_head_dim=int(gdp.get("v_head_dim", 64)),
            gdp_conv_kernel=int(gdp.get("conv_kernel_size", 4)),
            gdp_num_householder=int(gdp.get("num_householder", 3)),
            has_gdp_decay_lower_bound=has_lb,
            gdp_decay_lower_bound=float(lb_val) if has_lb else -1e30,
            num_residuals=int(wr.get("num_residuals", 3)),
            wide_max_forget=float(ret.get("max_forget", 0.1)),
            num_experts=int(moe.get("num_experts", 512)),
            num_experts_per_tok=int(moe.get("num_experts_per_tok", 10)),
            routed_scale=float(moe.get("routed_scale", 3.16)),
            expert_hidden_dim=int(moe.get("expert_hidden_dim", 4096)),
            expert_latent_dim=int(moe.get("expert_latent_dim", 768)),
            router_bias_in_score_space=(moe.get("router_bias_space", "score") == "score"),
            clamp_scale=float(d.get("squared_relu_tanh_clamp_scale", 16.0)),
            hybrid_layer_pattern=pattern,
            blocks=blocks,
            num_gdp_layers=n_gdp,
            num_dsa_layers=n_dsa,
            num_moe_layers=n_moe,
            num_dense_layers=n_dense,
        )


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf * inv * w.to(torch.float32)


def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    c = clamp_scale * torch.tanh(F.relu(xf) / clamp_scale)
    return c * c


def _wide_read_rmsnorm(
    streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float
) -> torch.Tensor:
    # streams: [T, R, H], read_logit: [R]
    w = torch.sigmoid(read_logit.to(torch.float32))  # [R]
    mixed = (w.view(1, -1, 1) * streams).sum(dim=1)    # [T, H]
    return _rms_norm(mixed, norm_w, eps)


def _wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    ret_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    wf = 2.0 * torch.sigmoid(write_logit.to(torch.float32))                        # [R]
    rf = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit.to(torch.float32))  # [R]
    return streams * rf[None, :, None] + update.to(torch.float32).unsqueeze(1) * wf[None, :, None]


def _causal_conv4_silu(
    x: torch.Tensor, w: torch.Tensor, hist: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # x: [T, C], w: [C, 4], hist: [3, C]
    T = x.shape[0]
    ext = torch.cat([hist, x.to(torch.float32)], dim=0)
    y = (
        ext[0:T] * w[:, 0].unsqueeze(0)
        + ext[1 : T + 1] * w[:, 1].unsqueeze(0)
        + ext[2 : T + 2] * w[:, 2].unsqueeze(0)
        + ext[3 : T + 3] * w[:, 3].unsqueeze(0)
    )
    return F.silu(y), ext[T : T + 3].clone()


class Int8Lin(nn.Module):
    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.q, self.scale)


class WideConn(nn.Module):
    def __init__(self, read_logit: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor):
        super().__init__()
        self.register_buffer("read_logit", read_logit, persistent=False)
        self.register_buffer("write_logit", write_logit, persistent=False)
        self.register_buffer("ret_logit", ret_logit, persistent=False)


class NemoChonkBlock(nn.Module):
    def __init__(self, spec: BlockSpec, attn_norm: torch.Tensor, attn_conn: WideConn, mixer: nn.ModuleDict, ffn_norm: Optional[torch.Tensor], ffn_conn: Optional[WideConn], ffn_mods: nn.ModuleDict, ffn_bufs: Dict[str, torch.Tensor]):
        super().__init__()
        self.spec = spec
        self.register_buffer("attn_norm", attn_norm, persistent=False)
        self.attn_conn = attn_conn
        self.mixer = mixer
        if ffn_norm is not None:
            self.register_buffer("ffn_norm", ffn_norm, persistent=False)
        else:
            self.ffn_norm = None
        self.ffn_conn = ffn_conn
        self.ffn_mods = ffn_mods
        for k, v in ffn_bufs.items():
            self.register_buffer(k, v, persistent=False)


@dataclass
class NemoChonkCache:
    max_ctx: int
    gdp_q_conv: List[torch.Tensor]
    gdp_k_conv: List[torch.Tensor]
    gdp_v_conv: List[torch.Tensor]
    gdp_ssm: List[torch.Tensor]
    dsa_k: List[torch.Tensor]
    dsa_v: List[torch.Tensor]
    slot_ids: torch.Tensor
    seq_len: int = 0

    @classmethod
    def create(cls, cfg: NemoChonkConfig, max_ctx: int = 2048, device: Optional[torch.device] = None) -> "NemoChonkCache":
        from siphon.kernels import is_fast_mode

        dev = device if device is not None else get_device()
        kv_dtype = torch.bfloat16 if (is_fast_mode() and dev.type == "tpu") else torch.float32
        dq = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim
        dk = cfg.gdp_n_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim
        dv = cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim
        return cls(
            max_ctx=max_ctx,
            gdp_q_conv=[torch.zeros((3, dq), dtype=torch.float32, device=dev) for _ in range(cfg.num_gdp_layers)],
            gdp_k_conv=[torch.zeros((3, dk), dtype=torch.float32, device=dev) for _ in range(cfg.num_gdp_layers)],
            gdp_v_conv=[torch.zeros((3, dv), dtype=torch.float32, device=dev) for _ in range(cfg.num_gdp_layers)],
            gdp_ssm=[
                torch.zeros((cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim), dtype=torch.float32, device=dev)
                for _ in range(cfg.num_gdp_layers)
            ],
            dsa_k=[torch.zeros((max_ctx, cfg.head_dim), dtype=kv_dtype, device=dev) for _ in range(cfg.num_dsa_layers)],
            dsa_v=[torch.zeros((max_ctx, cfg.head_dim), dtype=kv_dtype, device=dev) for _ in range(cfg.num_dsa_layers)],
            slot_ids=torch.arange(max_ctx, dtype=torch.long, device=dev),
            seq_len=0,
        )


def _read_linear_f32(reader: SafetensorsModelReader, weight_name: str) -> np.ndarray:
    """Read BF16 or FP8 block-32 linear weight from NemoChonk safetensors -> float32 [N, K]."""
    _, dtype_str, shape, _, _ = reader.get_tensor_header_info(weight_name)
    if dtype_str in ("BF16", "F32", "F16"):
        return reader.get_f32(weight_name)
    # FP8 E4M3FN with block-32 UE8M0 or F32 scale
    raw_u8 = reader.get_raw_u8_or_np(weight_name)
    base = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
    scale_name = None
    for cand in (base + ".qscale_weight", base + ".weight_scale", base + ".weight_scale_inv"):
        if reader.has_tensor(cand):
            scale_name = cand
            break
    w = E4M3_TABLE_NP[raw_u8].reshape(shape[0], shape[1] // 32, 32)
    if scale_name is None:
        return w.reshape(shape).astype(np.float32)
    _, s_dtype, _, _, _ = reader.get_tensor_header_info(scale_name)
    if s_dtype in ("U8", "F8_E8M0"):
        s_u8 = reader.get_raw_u8_or_np(scale_name)
        sc = UE8M0_TABLE_NP[s_u8].reshape(shape[0], shape[1] // 32, 1)
    else:
        sc = reader.get_f32(scale_name).reshape(shape[0], shape[1] // 32, 1)
    return (w * sc).reshape(shape).astype(np.float32)


class NemoChonkModel(nn.Module):
    """Full Mistral 5 NemoChonk Nano model in PyTorch + TorchTPU + google/tpu-sync."""

    def __init__(
        self,
        cfg: NemoChonkConfig,
        embed_q: torch.Tensor,
        embed_scale: torch.Tensor,
        readout_logit: torch.Tensor,
        final_norm: torch.Tensor,
        lm_head: Int8Lin,
        blocks: List[NemoChonkBlock],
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
        self.register_buffer("readout_logit", readout_logit, persistent=False)
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.lm_head = lm_head
        if lm_head_cm is not None:
            self.register_buffer("lm_head_cm", lm_head_cm, persistent=False)
        else:
            self.lm_head_cm = None
        self.blocks = nn.ModuleList(blocks)
        self.expert_pool = expert_pool
        self.expert_layout = expert_layout

    def create_cache(self, max_ctx: int = 2048) -> NemoChonkCache:
        return NemoChonkCache.create(self.cfg, max_ctx=max_ctx, device=self.device)

    def _run_gdp(self, blk: NemoChonkBlock, x: torch.Tensor, cache: NemoChonkCache) -> torch.Tensor:
        cfg = self.cfg
        T = x.shape[0]
        gi = blk.spec.gdp_idx
        H = cfg.gdp_n_v_heads
        dk, dv, n_hh = cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_num_householder
        m = blk.mixer

        q_raw = m["wq"](x)
        k_raw = m["wk"](x)
        v_raw = m["wv"](x)
        z = m["wo_gate"](x)
        dec_raw = m["w_decay"](x)
        beta_raw = m["w_beta"](x)

        q_c, cache.gdp_q_conv[gi] = _causal_conv4_silu(q_raw, blk.get_buffer("q_conv1d"), cache.gdp_q_conv[gi])
        k_c, cache.gdp_k_conv[gi] = _causal_conv4_silu(k_raw, blk.get_buffer("k_conv1d"), cache.gdp_k_conv[gi])
        v_c, cache.gdp_v_conv[gi] = _causal_conv4_silu(v_raw, blk.get_buffer("v_conv1d"), cache.gdp_v_conv[gi])

        q_h = q_c.reshape(T, H, dk)
        q_h = q_h * torch.rsqrt(torch.sum(q_h * q_h, dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(dk))
        k_h = k_c.reshape(T, H, n_hh, dk)
        k_h = k_h * torch.rsqrt(torch.sum(k_h * k_h, dim=-1, keepdim=True) + 1e-6)
        v_h = v_c.reshape(T, H, n_hh, dv)
        beta = torch.sigmoid(beta_raw.reshape(T, H, n_hh))

        neg_exp_a = -torch.exp(blk.get_buffer("A_log"))
        d_in = dec_raw + blk.get_buffer("dt_bias").unsqueeze(0)
        sp = torch.where(d_in > 20.0, d_in, torch.log1p(torch.exp(torch.clamp(d_in, max=20.0))))
        log_dec = neg_exp_a.unsqueeze(0) * sp
        if cfg.has_gdp_decay_lower_bound:
            log_dec = torch.clamp(log_dec, min=cfg.gdp_decay_lower_bound)
        decay = torch.exp(log_dec)  # [T, H]

        S = cache.gdp_ssm[gi]  # [H, dv, dk]
        outs = []
        for t in range(T):
            S = S * decay[t][:, None, None]
            for hh in range(n_hh):
                kt = k_h[t, :, hh, :]       # [H, dk]
                vt = v_h[t, :, hh, :]       # [H, dv]
                bt = beta[t, :, hh]         # [H]
                kv = (S * kt.unsqueeze(1)).sum(dim=-1)
                delta = (vt - kv) * bt.unsqueeze(-1)
                S = S + delta.unsqueeze(-1) * kt.unsqueeze(1)
            ot = (S * q_h[t].unsqueeze(1)).sum(dim=-1)
            outs.append(ot)
        cache.gdp_ssm[gi] = S
        o = torch.stack(outs, dim=0)  # [T, H, dv]

        # NemoChonk GDP o_norm_gated: g = o * silu(z), THEN per-head RMSNorm with o_norm [H, dv]!
        g = o * F.silu(z.reshape(T, H, dv))
        o_norm_w = blk.get_buffer("o_norm").reshape(1, H, dv)
        o_n = _rms_norm(g, o_norm_w, cfg.norm_eps).reshape(T, H * dv)
        return m["wo"](o_n)

    def _run_dsa(
        self, blk: NemoChonkBlock, x: torch.Tensor, cache: NemoChonkCache, pos_start: int
    ) -> torch.Tensor:
        cfg = self.cfg
        T = x.shape[0]
        di = blk.spec.dsa_idx
        n_head, hd = cfg.n_heads, cfg.head_dim
        m = blk.mixer

        q = m["wq"](x).reshape(T, n_head, hd)
        k = m["wk"](x)  # [T, hd]
        v = m["wv"](x)  # [T, hd]

        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)
        k_cache, v_cache = cache.dsa_k[di], cache.dsa_v[di]
        k_cache[positions] = k.to(k_cache.dtype)
        v_cache[positions] = v.to(v_cache.dtype)

        cap = k_cache.shape[0]
        slot_ids = torch.arange(cap, dtype=torch.long, device=self.device)
        causal = slot_ids.unsqueeze(0) <= positions.unsqueeze(1)

        scores = bf16_einsum_f32("thd,sd->ths", q, k_cache) / math.sqrt(hd)
        scores = torch.where(causal.unsqueeze(1), scores, torch.full_like(scores, -1e30))
        probs = torch.softmax(scores, dim=-1)
        attn_out = bf16_einsum_f32("ths,sd->thd", probs, v_cache)
        return m["wo"](attn_out.reshape(T, n_head * hd))

    def _eval_mxfp4_moe(
        self, latent: torch.Tensor, slot_mat: List[List[int]], top_w: torch.Tensor
    ) -> torch.Tensor:
        """Compiled pure-int32 OCP MXFP4 Latent MoE evaluation (Tokamax ragged_dot + decode)."""
        T, L = latent.shape
        K = self.cfg.num_experts_per_tok
        I = self.cfg.expert_hidden_dim
        lay = self.expert_layout
        x_b = latent.to(torch.float32)
        top_w_f = top_w.to(torch.float32)
        c_scale = self.cfg.clamp_scale

        from siphon.kernels import (
            eval_mxfp4_colmajor_decode_pallas,
            eval_mxfp4_colmajor_prefill_pallas,
            eval_mxfp4_experts_decode_fast,
            eval_mxfp4_moe_ragged,
            is_fast_mode,
        )

        if is_fast_mode() and self.device.type == "tpu":
            if lay.get("colmajor", False):
                if T == 1:
                    pal = eval_mxfp4_colmajor_decode_pallas(
                        self.expert_pool.hbm_pool, slot_mat[0], x_b[0], top_w_f[0], lay, c_scale
                    )
                    if pal is not None:
                        return pal.unsqueeze(0)
                else:
                    pal = eval_mxfp4_colmajor_prefill_pallas(
                        self.expert_pool.hbm_pool, x_b, slot_mat, top_w_f, lay, c_scale
                    )
                    if pal is not None:
                        return pal
            if T == 1:
                return eval_mxfp4_experts_decode_fast(
                    self.expert_pool.hbm_pool, slot_mat[0], x_b[0], top_w_f[0], lay, c_scale
                ).unsqueeze(0)
            ragged_out = eval_mxfp4_moe_ragged(
                self.expert_pool.hbm_pool, x_b, slot_mat, top_w_f, lay, c_scale
            )
            if ragged_out is not None:
                return ragged_out

        def _run_chunk(sids: List[int], w_kt: torch.Tensor) -> torch.Tensor:
            idx_t = torch.tensor(sids, dtype=torch.long, device=self.device)
            blobs = self.expert_pool.hbm_pool.index_select(0, idx_t)
            w1, w2 = dequant_pair_mxfp4_blobs(blobs, lay)  # [K, I, L], [K, L, I]
            if T == 1:
                h1 = bf16_einsum_f32("kil,l->ki", w1, x_b[0])
                act = _clamped_relu2(h1, c_scale)
                y = bf16_einsum_f32("kli,ki->kl", w2, act)
                return (w_kt[:, 0].unsqueeze(-1) * y).sum(dim=0).unsqueeze(0)
            h1 = bf16_einsum_f32("kil,tl->kti", w1, x_b)
            act = _clamped_relu2(h1, c_scale)
            y = bf16_einsum_f32("kli,kti->ktl", w2, act)
            return (w_kt.unsqueeze(-1) * y).sum(dim=0)

        if T == 1:
            return _run_chunk(slot_mat[0], top_w_f[0].unsqueeze(1))

        by_slot: Dict[int, List[Tuple[int, int]]] = {}
        for t in range(T):
            for k, sid in enumerate(slot_mat[t]):
                by_slot.setdefault(sid, []).append((t, k))
        top_w_np = top_w_f.cpu().numpy()
        items = list(by_slot.items())
        out = torch.zeros((T, L), dtype=torch.float32, device=self.device)
        for c0 in range(0, len(items), K):
            chunk = items[c0 : c0 + K]
            sids = [sid for sid, _ in chunk]
            w_np = np.zeros((K, T), dtype=np.float32)
            for idx_c, (_, pairs) in enumerate(chunk):
                for t_i, k_i in pairs:
                    w_np[idx_c, t_i] += top_w_np[t_i, k_i]
            while len(sids) < K:
                sids.append(sids[0])
            out = out + _run_chunk(sids, torch.from_numpy(w_np).to(self.device))
            if self.device.type == "tpu" and len(items) > K:
                torch.accelerator.synchronize()
        return out

    @torch.inference_mode()
    def forward(
        self,
        token_ids: np.ndarray | Sequence[int],
        cache: NemoChonkCache,
        return_last_only: bool = True,
        valid_len: Optional[int] = None,
    ) -> torch.Tensor:
        ids = torch.tensor([int(t) for t in token_ids], dtype=torch.long, device=self.device)
        T = int(ids.shape[0])
        vlen = T if valid_len is None else int(valid_len)
        pos_start = cache.seq_len
        cfg = self.cfg

        from siphon.kernels import (
            is_fast_mode,
            nemochonk_dense_ffn_fast,
            nemochonk_dsa_post_fast,
            nemochonk_dsa_pre_fast,
            nemochonk_gdp_block_fast,
            nemochonk_moe_combine_fast,
            nemochonk_shortcut_router_fast,
        )

        use_fast = is_fast_mode() and self.device.type == "tpu"
        positions = pos_start + torch.arange(T, dtype=torch.long, device=self.device)

        emb = self.embed_q[ids].to(torch.float32) * self.embed_scale[ids].unsqueeze(-1)
        streams = emb.unsqueeze(1).expand(T, cfg.num_residuals, cfg.dim).clone()
        record_layer("embed", streams)

        for blk in self.blocks:
            spec = blk.spec
            # Shortcut MoE reads BEFORE mixer writes!
            if spec.ffn == "moe":
                if use_fast:
                    top_idx, top_w, latent = nemochonk_shortcut_router_fast(streams, blk, cfg)
                else:
                    x_sc = _wide_read_rmsnorm(
                        streams,
                        blk.get_buffer("shortcut_read_logit"),
                        blk.get_buffer("shortcut_pre_norm"),
                        cfg.norm_eps,
                    )
                    r_logits = blk.ffn_mods["gate"](x_sc)
                    probs = torch.sigmoid(r_logits)
                    if cfg.router_bias_in_score_space:
                        scores = probs + blk.get_buffer("router_biases").unsqueeze(0)
                    else:
                        scores = r_logits + blk.get_buffer("router_biases").unsqueeze(0)
                    _, top_idx = torch.topk(scores, cfg.num_experts_per_tok, dim=-1)
                    top_p = torch.gather(probs, -1, top_idx)
                    top_w = top_p * (cfg.routed_scale / (torch.sum(top_p, dim=-1, keepdim=True) + 1e-20))
                    latent = blk.ffn_mods["down_proj"](x_sc)

            # Mixer (GDP or DSA)
            if use_fast:
                if spec.mixer == "gdp":
                    gi = spec.gdp_idx
                    streams, cache.gdp_q_conv[gi], cache.gdp_k_conv[gi], cache.gdp_v_conv[gi], cache.gdp_ssm[gi] = (
                        nemochonk_gdp_block_fast(
                            streams, blk,
                            cache.gdp_q_conv[gi], cache.gdp_k_conv[gi], cache.gdp_v_conv[gi],
                            cache.gdp_ssm[gi], cfg, valid_len=vlen,
                        )
                    )
                else:
                    di = spec.dsa_idx
                    q, k, v = nemochonk_dsa_pre_fast(streams, blk, cfg)
                    cache.dsa_k[di][positions] = k.to(cache.dsa_k[di].dtype)
                    cache.dsa_v[di][positions] = v.to(cache.dsa_v[di].dtype)
                    streams = nemochonk_dsa_post_fast(
                        streams, q, cache.dsa_k[di], cache.dsa_v[di], positions, cache.slot_ids, blk, cfg
                    )
            else:
                x_attn = _wide_read_rmsnorm(streams, blk.attn_conn.read_logit, blk.attn_norm, cfg.norm_eps)
                if spec.mixer == "gdp":
                    m_out = self._run_gdp(blk, x_attn, cache)
                else:
                    m_out = self._run_dsa(blk, x_attn, cache, pos_start)
                streams = _wide_write(streams, m_out, blk.attn_conn.write_logit, blk.attn_conn.ret_logit, cfg.wide_max_forget)

            # FFN
            if spec.ffn == "dense":
                if use_fast:
                    streams = nemochonk_dense_ffn_fast(streams, blk, cfg)
                else:
                    x_ffn = _wide_read_rmsnorm(streams, blk.ffn_conn.read_logit, blk.ffn_norm, cfg.norm_eps)
                    h_d = _clamped_relu2(blk.ffn_mods["w1"](x_ffn), cfg.clamp_scale)
                    f_out = blk.ffn_mods["w2"](h_d)
                    streams = _wide_write(streams, f_out, blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit, cfg.wide_max_forget)
            elif spec.ffn == "moe":
                top_idx_np = top_idx[:vlen].cpu().numpy()
                layer_base = spec.moe_idx * cfg.num_experts
                routed_parts = []
                step_t = max(1, min(vlen, max(1, self.expert_pool.hbm_slots // cfg.num_experts_per_tok)))
                for t0 in range(0, vlen, step_t):
                    t1 = min(vlen, t0 + step_t)
                    flat_gids = [layer_base + int(e) for e in top_idx_np[t0:t1].reshape(-1)]
                    flat_slots = self.expert_pool.ensure_resident_batch(flat_gids)
                    slot_mat = [
                        flat_slots[r * cfg.num_experts_per_tok : (r + 1) * cfg.num_experts_per_tok]
                        for r in range(t1 - t0)
                    ]
                    routed_parts.append(self._eval_mxfp4_moe(latent[t0:t1], slot_mat, top_w[t0:t1]))
                routed_lat = routed_parts[0] if len(routed_parts) == 1 else torch.cat(routed_parts, dim=0)
                if vlen < T:
                    pad_z = torch.zeros((T - vlen, cfg.expert_latent_dim), dtype=routed_lat.dtype, device=self.device)
                    routed_lat = torch.cat([routed_lat, pad_z], dim=0)

                if use_fast:
                    streams = nemochonk_moe_combine_fast(streams, routed_lat, blk, cfg)
                else:
                    x_ffn = _wide_read_rmsnorm(streams, blk.ffn_conn.read_logit, blk.ffn_norm, cfg.norm_eps)
                    sh_h = _clamped_relu2(blk.ffn_mods["shared_w1"](x_ffn), cfg.clamp_scale)
                    sh_out = blk.ffn_mods["shared_w2"](sh_h)
                    routed_out = blk.ffn_mods["up_proj"](_rms_norm(routed_lat, blk.get_buffer("latent_norm"), cfg.norm_eps))
                    streams = _wide_write(
                        streams, routed_out + sh_out, blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit, cfg.wide_max_forget
                    )
            record_layer(f"block.{spec.block_idx:02d}", streams)

        cache.seq_len += vlen
        s_sel = streams[vlen - 1 : vlen] if return_last_only else streams[:vlen]
        h_final = _wide_read_rmsnorm(s_sel, self.readout_logit, self.final_norm, cfg.norm_eps)
        if use_fast and self.lm_head_cm is not None:
            from siphon.kernels import pallas_int8_colmajor_gemv_fast
            from siphon.quant import bf16_matmul_f32

            if int(h_final.shape[0]) == 1:
                pal = pallas_int8_colmajor_gemv_fast(h_final, self.lm_head_cm, self.lm_head.scale, cfg.vocab_size)
                if pal is not None:
                    return pal
            return bf16_matmul_f32(h_final, self.lm_head_cm[:, : cfg.vocab_size]) * self.lm_head.scale.to(torch.float32)
        return self.lm_head(h_final)

    @classmethod
    def from_safetensors(
        cls,
        model_dir: str | Path,
        *,
        hbm_expert_gb: float = 6.5,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ) -> "NemoChonkModel":
        t0 = time.perf_counter()
        dev = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        model_dir = Path(model_dir)
        cfg = NemoChonkConfig.from_params_json(model_dir / "params.json")
        reader = SafetensorsModelReader(model_dir)

        from siphon.kernels import is_fast_mode

        use_cm = is_fast_mode() and dev.type == "tpu" and can_use_colmajor_pair(
            cfg.expert_hidden_dim, cfg.expert_latent_dim, cfg.expert_latent_dim, cfg.expert_hidden_dim
        )
        layout = pair_mxfp4_layout(
            cfg.expert_hidden_dim, cfg.expert_latent_dim, cfg.expert_latent_dim, cfg.expert_hidden_dim, colmajor=use_cm
        )
        slot_rows, slot_cols = layout["slot_shape"]
        slot_bytes = slot_rows * slot_cols * 4
        total_experts = cfg.num_moe_layers * cfg.num_experts
        hbm_slots = max(cfg.num_experts_per_tok * 2, int((hbm_expert_gb * (1024**3)) // slot_bytes))

        print(
            f"[siphon/torch] Loading NemoChonk Nano from {model_dir} on {dev} "
            f"(blocks={len(cfg.blocks)}, MoE={cfg.num_moe_layers}x{cfg.num_experts}, "
            f"MXFP4 slot={slot_bytes/1e6:.2f} MB, HBM pool={min(hbm_slots, total_experts)} / {total_experts})",
            flush=True,
        )

        def load_lin(name: str) -> Int8Lin:
            q_np, s_np = quantize_int8_rowwise_np(_read_linear_f32(reader, name))
            return Int8Lin(
                torch.from_numpy(q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(s_np).to(device=dev, dtype=torch.float32),
            )

        def load_f32(name: str) -> torch.Tensor:
            return torch.from_numpy(reader.get_f32(name)).to(device=dev, dtype=torch.float32)

        def load_wc(prefix: str) -> WideConn:
            return WideConn(
                read_logit=load_f32(f"{prefix}.reader.read_logit").reshape(-1),
                write_logit=load_f32(f"{prefix}.writer.write_logit").reshape(-1),
                ret_logit=load_f32(f"{prefix}.writer.discount.retention_logit").reshape(-1),
            )

        emb_q_np, emb_s_np = quantize_int8_rowwise_np(reader.get_f32("tok_embeddings.weight"))
        embed_q = torch.from_numpy(emb_q_np).to(device=dev, dtype=torch.int8)
        embed_scale = torch.from_numpy(emb_s_np).to(device=dev, dtype=torch.float32)
        readout_logit = load_f32("wide_residual_readout.read_logit").reshape(-1)
        final_norm = load_f32("norm.weight").reshape(-1)
        from siphon.kernels import is_fast_mode, pallas_int8_colmajor_pad_out

        lm_q_np, lm_s_np = quantize_int8_rowwise_np(_read_linear_f32(reader, "output.weight"))
        lm_head_cm = None
        if is_fast_mode() and dev.type == "tpu" and (cfg.dim % 128 == 0):
            o_pad = pallas_int8_colmajor_pad_out(cfg.vocab_size)
            cm_np = np.zeros((cfg.dim, o_pad), dtype=np.int8)
            cm_np[:, : cfg.vocab_size] = lm_q_np.T
            lm_head_cm = torch.from_numpy(cm_np).to(device=dev, dtype=torch.int8)
            del cm_np
            lm_head = Int8Lin(
                torch.empty((0, cfg.dim), dtype=torch.int8, device=dev),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np
        else:
            lm_head = Int8Lin(
                torch.from_numpy(lm_q_np).to(device=dev, dtype=torch.int8),
                torch.from_numpy(lm_s_np).to(device=dev, dtype=torch.float32),
            )
            del lm_q_np, lm_s_np

        blocks: List[NemoChonkBlock] = []
        for spec in cfg.blocks:
            mp = f"layers.{spec.mixer_sublayer}"
            attn_norm = load_f32(f"{mp}.attention_norm.weight").reshape(-1)
            attn_conn = load_wc(f"{mp}.attention_connection")
            mixer = nn.ModuleDict()
            extra_bufs: Dict[str, torch.Tensor] = {}

            if spec.mixer == "gdp":
                ap = f"{mp}.attention"
                mixer["wq"] = load_lin(f"{ap}.wq.weight")
                mixer["wk"] = load_lin(f"{ap}.wk.weight")
                mixer["wv"] = load_lin(f"{ap}.wv.weight")
                mixer["wo_gate"] = load_lin(f"{ap}.wo_gate.weight")
                mixer["w_decay"] = load_lin(f"{ap}.w_decay.weight")
                mixer["w_beta"] = load_lin(f"{ap}.w_beta.weight")
                mixer["wo"] = load_lin(f"{ap}.wo.weight")
                extra_bufs["q_conv1d"] = load_f32(f"{ap}.q_conv1d.weight").reshape(-1, cfg.gdp_conv_kernel)
                extra_bufs["k_conv1d"] = load_f32(f"{ap}.k_conv1d.weight").reshape(-1, cfg.gdp_conv_kernel)
                extra_bufs["v_conv1d"] = load_f32(f"{ap}.v_conv1d.weight").reshape(-1, cfg.gdp_conv_kernel)
                extra_bufs["A_log"] = load_f32(f"{ap}.decay.A_log").reshape(-1)
                extra_bufs["dt_bias"] = load_f32(f"{ap}.decay.dt_bias").reshape(-1)
                extra_bufs["o_norm"] = load_f32(f"{ap}.o_norm.weight").reshape(-1)
            else:
                ap = f"{mp}.attention"
                mixer["wq"] = load_lin(f"{ap}.wq.weight")
                mixer["wk"] = load_lin(f"{ap}.wk.weight")
                mixer["wv"] = load_lin(f"{ap}.wv.weight")
                mixer["wo"] = load_lin(f"{ap}.wo.weight")

            ffn_norm = None
            ffn_conn = None
            ffn_mods = nn.ModuleDict()
            if spec.ffn == "dense":
                fp = f"layers.{spec.ffn_sublayer}"
                ffn_norm = load_f32(f"{fp}.ffn_norm.weight").reshape(-1)
                ffn_conn = load_wc(f"{fp}.ffn_connection")
                ffn_mods["w1"] = load_lin(f"{fp}.ffn.ffn.w1.weight")
                ffn_mods["w2"] = load_lin(f"{fp}.ffn.ffn.w2.weight")
            elif spec.ffn == "moe":
                fp = f"layers.{spec.ffn_sublayer}"
                ffn_norm = load_f32(f"{fp}.ffn_norm.weight").reshape(-1)
                ffn_conn = load_wc(f"{fp}.ffn_connection")
                extra_bufs["shortcut_read_logit"] = load_f32(f"{fp}.shortcut_moe_reader.read_logit").reshape(-1)
                if reader.has_tensor(f"{fp}.shortcut_moe_pre_norm.weight"):
                    extra_bufs["shortcut_pre_norm"] = load_f32(f"{fp}.shortcut_moe_pre_norm.weight").reshape(-1)
                else:
                    extra_bufs["shortcut_pre_norm"] = torch.ones(cfg.dim, dtype=torch.float32, device=dev)
                ffn_mods["gate"] = load_lin(f"{fp}.gate.weight")
                extra_bufs["router_biases"] = load_f32(f"{fp}.router_biases").reshape(-1)
                ffn_mods["down_proj"] = load_lin(f"{fp}.routed_expert_down_proj.weight")
                extra_bufs["latent_norm"] = load_f32(f"{fp}.routed_expert_norm.weight").reshape(-1)
                ffn_mods["up_proj"] = load_lin(f"{fp}.routed_expert_up_proj.weight")
                ffn_mods["shared_w1"] = load_lin(f"{fp}.shared_experts.w1.weight")
                ffn_mods["shared_w2"] = load_lin(f"{fp}.shared_experts.w2.weight")

            blocks.append(NemoChonkBlock(spec, attn_norm, attn_conn, mixer, ffn_norm, ffn_conn, ffn_mods, extra_bufs))
            if (spec.block_idx + 1) % 10 == 0 or spec.block_idx == len(cfg.blocks) - 1:
                print(f"[siphon/torch]   loaded NemoChonk dense trunk block {spec.block_idx+1}/{len(cfg.blocks)}", flush=True)

        moe_sublayers = [spec.ffn_sublayer for spec in cfg.blocks if spec.ffn == "moe"]

        def _load_nemochonk_expert(gid: int) -> np.ndarray:
            moe_idx = gid // cfg.num_experts
            e = gid % cfg.num_experts
            ep = f"layers.{moe_sublayers[moe_idx]}.experts.{e}"
            return pack_pair_mxfp4(
                reader.get_raw_u8_or_np(f"{ep}.w1.weight"),
                reader.get_raw_u8_or_np(f"{ep}.w1.weight_scale"),
                reader.get_raw_u8_or_np(f"{ep}.w2.weight"),
                reader.get_raw_u8_or_np(f"{ep}.w2.weight_scale"),
                layout,
            )

        pool = TpuSyncExpertPool(
            num_layers=cfg.num_moe_layers,
            num_experts_per_layer=cfg.num_experts,
            slot_shape=(slot_rows, slot_cols),
            hbm_slots=hbm_slots,
            use_tpu_sync=use_tpu_sync,
            enable_shm=enable_shm,
            model_uid="nemochonk_nano_mxfp4_cm" if use_cm else "nemochonk_nano_mxfp4",
            on_demand_loader=_load_nemochonk_expert,
            ssd_loader_workers=8,
            device=dev,
        )

        # Warm-fill initial experts via on-demand SSD loader (keep reader open for Tier-3 misses)
        pool.finalize_loading(warm_priority_ids=list(range(min(hbm_slots, 256))))
        sync_device(dev)
        print(
            f"[siphon/torch] NemoChonk Nano ready in {time.perf_counter()-t0:.1f}s "
            f"(expert backend: {pool.backend_name})",
            flush=True,
        )
        return cls(
            cfg=cfg,
            embed_q=embed_q,
            embed_scale=embed_scale,
            readout_logit=readout_logit,
            final_norm=final_norm,
            lm_head=lm_head,
            blocks=blocks,
            expert_pool=pool,
            expert_layout=layout,
            lm_head_cm=lm_head_cm,
            device=dev,
        )
