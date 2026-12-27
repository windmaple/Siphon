"""Synthetic unit tests for Gemma 4 31B (`siphon.models.gemma4`)."""

from __future__ import annotations

import numpy as np
import torch

from siphon.engine import format_chat_prompt
from siphon.models.gemma4 import (
    Gemma4Config,
    Gemma4LayerTrunk,
    Gemma4Model,
    _make_inv_freq_proportional,
    _make_inv_freq_swa,
    _pack_ffn_slice_int4_g64,
)
from siphon.quant import pair_int4_g64_layout, quantize_int4_g64_np
from siphon.tpu_sync_pool import TpuSyncExpertPool


def test_gemma4_proportional_rope_and_chat_template():
    inv_f = _make_inv_freq_proportional(512, 1000000.0, 0.25)
    assert inv_f.shape == (256,)
    assert np.all(inv_f[:64] > 0.0)
    assert np.all(inv_f[64:] == 0.0)

    inv_swa = _make_inv_freq_swa(256, 10000.0)
    assert inv_swa.shape == (128,)
    assert np.all(inv_swa > 0.0)

    prompt = format_chat_prompt("gemma4", [{"role": "user", "content": "Hello"}])
    assert prompt == "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def test_gemma4_forward_chunked_invariance_and_k_eq_v():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cfg = Gemma4Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        sliding_window=16,
        layer_types=("sliding_attention", "full_attention"),
        ffn_slices=2,
        final_logit_softcapping=30.0,
    )
    dev = torch.device("cpu")

    def mk_lin(r: int, c: int):
        p, s = quantize_int4_g64_np((rng.standard_normal((r, c)) * 0.02).astype(np.float32))
        return Gemma4Model._make_i4_lin(p, s, dev)

    ep, es = quantize_int4_g64_np((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.02).astype(np.float32))
    emb = Gemma4Model._make_embed_head(ep, es, dev)
    emb.lm_chunk_rows = 128

    layers = []
    for il in range(cfg.num_hidden_layers):
        swa = cfg.is_swa[il]
        hd = cfg.head_dim if swa else cfg.global_head_dim
        nkv = cfg.num_key_value_heads if swa else cfg.num_global_key_value_heads
        layers.append(
            Gemma4LayerTrunk(
                is_swa=swa,
                head_dim=hd,
                n_kv=nkv,
                wq=mk_lin(cfg.num_attention_heads * hd, cfg.hidden_size),
                wk=mk_lin(nkv * hd, cfg.hidden_size),
                wv=mk_lin(nkv * hd, cfg.hidden_size) if swa else None,  # k_eq_v on full layer
                wo=mk_lin(cfg.hidden_size, cfg.num_attention_heads * hd),
                q_norm=torch.ones(hd),
                k_norm=torch.ones(hd),
                input_layernorm=torch.ones(cfg.hidden_size),
                post_attention_layernorm=torch.ones(cfg.hidden_size),
                pre_feedforward_layernorm=torch.ones(cfg.hidden_size),
                post_feedforward_layernorm=torch.ones(cfg.hidden_size),
                layer_scalar=torch.tensor([0.95], dtype=torch.float32),
            )
        )

    slice_i = cfg.intermediate_size // cfg.ffn_slices
    lay = pair_int4_g64_layout(2 * slice_i, cfg.hidden_size, cfg.hidden_size, slice_i)
    pool = TpuSyncExpertPool(
        num_layers=cfg.num_hidden_layers,
        num_experts_per_layer=cfg.ffn_slices,
        slot_shape=lay["slot_shape"],
        hbm_slots=2,
        use_tpu_sync=False,
        eviction_policy="mru",
        device=dev,
    )
    for il in range(cfg.num_hidden_layers):
        blobs = []
        for _s in range(cfg.ffn_slices):
            gp, gs = quantize_int4_g64_np((rng.standard_normal((slice_i, cfg.hidden_size)) * 0.02).astype(np.float32))
            up, us = quantize_int4_g64_np((rng.standard_normal((slice_i, cfg.hidden_size)) * 0.02).astype(np.float32))
            dp, ds = quantize_int4_g64_np((rng.standard_normal((cfg.hidden_size, slice_i)) * 0.02).astype(np.float32))
            blobs.append(_pack_ffn_slice_int4_g64(gp, gs, up, us, dp, ds, lay))
        pool.populate_batch([pool.global_id(il, s) for s in range(cfg.ffn_slices)], np.stack(blobs, axis=0))
    pool.finalize_loading()

    model = Gemma4Model(
        cfg=cfg,
        embed_head=emb,
        lm_head_separate=None,
        final_norm=torch.ones(cfg.hidden_size),
        inv_freq_swa=torch.from_numpy(_make_inv_freq_swa(cfg.head_dim, cfg.rope_theta_swa)),
        inv_freq_full=torch.from_numpy(
            _make_inv_freq_proportional(cfg.global_head_dim, cfg.rope_theta_full, cfg.partial_rotary_factor_full)
        ),
        layers=layers,
        expert_pool=pool,
        slice_layout=lay,
        device=dev,
    )

    c1 = model.create_cache(max_ctx=32)
    out_full = model.forward([1, 2, 3, 4, 5], c1, return_last_only=True)
    c2 = model.create_cache(max_ctx=32)
    model.forward([1, 2, 3], c2, return_last_only=True)
    out_chunked = model.forward([4, 5], c2, return_last_only=True)

    assert out_full.shape == (1, cfg.vocab_size)
    assert torch.isfinite(out_full).all()
    assert float(out_full.abs().max()) <= cfg.final_logit_softcapping + 1e-4
    assert float((out_full - out_chunked).abs().max()) < 1e-2
