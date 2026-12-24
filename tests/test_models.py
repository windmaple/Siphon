"""End-to-end synthetic tests for TorchTPU Inkling2Model and Qwen4Model."""

from __future__ import annotations

import numpy as np
import torch

from siphon.models.inkling2 import (
    Inkling2Config,
    Inkling2LayerTrunk,
    Inkling2Model,
    _shortconv4_seq,
)
from siphon.models.qwen4 import (
    DummyPleTable,
    HcBlockWeights,
    Int8LinearWeights,
    Qwen4Config,
    Qwen4LayerTrunk,
    Qwen4Model,
    Qwen4PleWeights,
)
from siphon.quant import (
    inkling2_expert_layout,
    pack_inkling2_expert_nvfp4,
    pack_qwen4_expert_int4_g64,
    quantize_int8_rowwise_np,
    qwen4_expert_layout,
)
from siphon.tpu_sync_pool import TpuSyncExpertPool, get_device


def test_shortconv4_prefill_matches_decode():
    dev = get_device()
    rng = np.random.default_rng(7)
    T, C, n_heads = 6, 32, 2
    x = torch.from_numpy(rng.normal(0, 1.0, size=(T, C)).astype(np.float32)).to(dev)
    sw = torch.from_numpy(rng.normal(0, 0.5, size=(C, 4)).astype(np.float32)).to(dev)
    dt = torch.from_numpy(rng.normal(0, 0.5, size=(T, n_heads * 4)).astype(np.float32)).to(dev)
    h0 = torch.zeros((3, C), dtype=torch.float32, device=dev)

    y_pf, h_pf = _shortconv4_seq(x, sw, h0, dt, n_heads)
    h_cur = h0
    ys = []
    for t in range(T):
        yt, h_cur = _shortconv4_seq(x[t : t + 1], sw, h_cur, dt[t : t + 1], n_heads)
        ys.append(yt)
    y_dec = torch.cat(ys, dim=0)
    assert np.max(np.abs(y_pf.cpu().numpy() - y_dec.cpu().numpy())) < 1e-5
    assert np.max(np.abs(h_pf.cpu().numpy() - h_cur.cpu().numpy())) < 1e-5


def test_tiny_inkling2_prefill_and_decode():
    dev = get_device()
    rng = np.random.default_rng(42)
    cfg = Inkling2Config(
        hidden_size=64,
        num_hidden_layers=6,
        vocab_size=128,
        unpadded_vocab_size=120,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        d_rel=8,
        rel_extent=32,
        sliding_window_size=16,
        n_layers_per_attn_res_block=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=32,
        core_start=2,
        core_end=4,
        num_passes=3,
        gate_rank=16,
        local_layer_ids=(0, 1, 2, 4, 5),
    )
    D, I = cfg.hidden_size, cfg.intermediate_size
    n_head, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q_dim, kv_dim = n_head * hd, n_kv * hd
    is_swa = cfg.is_swa

    def rbf16(shape):
        return torch.from_numpy(rng.normal(0, 0.05, size=shape).astype(np.float32)).to(device=dev, dtype=torch.bfloat16)

    def rf32(shape):
        return torch.from_numpy(rng.normal(0, 0.05, size=shape).astype(np.float32)).to(device=dev, dtype=torch.float32)

    layers = []
    for ip in range(cfg.num_hidden_layers):
        swa = is_swa[ip]
        has_ctrl = cfg.core_start <= ip < cfg.core_end
        d = {
            "wq": rbf16((q_dim, D)),
            "wk": rbf16((kv_dim, D)),
            "wv": rbf16((kv_dim, D)),
            "wo": rbf16((D, q_dim)),
            "wr": rbf16((n_head * cfg.d_rel, D)),
            "attn_sink_proj": rbf16((n_head, D)),
            "gate_attn": rbf16((q_dim, D)),
            "q_l2_scale": torch.ones((n_head, hd), dtype=torch.float32, device=dev),
            "rel_l2_scale": torch.ones((n_head, cfg.d_rel), dtype=torch.float32, device=dev),
            "rel_logits_proj": rf32((cfg.d_rel, cfg.rel_extent)),
            "attn_sconv": rf32((D, 4)),
            "mlp_sconv": rf32((D, 4)),
            "k_sconv_static": rf32((kv_dim, 4)),
            "v_sconv_static": rf32((kv_dim, 4)),
            "mlp_norm": torch.ones((D,), dtype=torch.float32, device=dev),
            "router_w": rbf16((cfg.n_routed_experts, D)),
            "router_b": rf32((cfg.n_routed_experts,)),
        }
        if swa:
            d["attn_norm"] = torch.ones((D,), dtype=torch.float32, device=dev)
        else:
            d["q_input_norm"] = torch.ones((D,), dtype=torch.float32, device=dev)
            d["k_input_norm"] = torch.ones((D,), dtype=torch.float32, device=dev)
            d["v_input_norm"] = torch.ones((D,), dtype=torch.float32, device=dev)
            d["k_sconv_proj"] = rbf16((n_kv * 4, D))
            d["v_sconv_proj"] = rbf16((n_kv * 4, D))
        if has_ctrl:
            for cn in ("attn", "k", "v", "mlp"):
                d[f"ctrl_{cn}_down"] = rbf16((cfg.gate_rank, 2 * D))
                d[f"ctrl_{cn}_gain"] = rbf16((D, cfg.gate_rank))
                d[f"ctrl_{cn}_forget"] = rbf16((D, cfg.gate_rank))
        layers.append(Inkling2LayerTrunk(d, is_swa=swa, has_controllers=has_ctrl))

    layout = inkling2_expert_layout(D, I)
    slot_rows, slot_cols = layout["slot_shape"]
    pool = TpuSyncExpertPool(
        num_layers=cfg.num_hidden_layers,
        num_experts_per_layer=cfg.n_routed_experts,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=16,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        for ip in range(cfg.num_hidden_layers):
            packed = np.empty((cfg.n_routed_experts, slot_rows, slot_cols), dtype=np.int32)
            gids = []
            for e in range(cfg.n_routed_experts):
                w13_p = rng.integers(0, 256, size=(2 * I, D // 2), dtype=np.uint8)
                w13_s = rng.integers(40, 72, size=(2 * I, D // 16), dtype=np.uint8)
                w2_p = rng.integers(0, 256, size=(D, I // 2), dtype=np.uint8)
                w2_s = rng.integers(40, 72, size=(D, I // 16), dtype=np.uint8)
                packed[e] = pack_inkling2_expert_nvfp4(w13_p, w13_s, 0.05, w2_p, w2_s, 0.05, layout)
                gids.append(pool.global_id(ip, e))
            pool.populate_batch(gids, packed)
        pool.finalize_loading()

        attn_q = [rf32((D,)) if is_swa[i + 1] else rf32((3, D)) for i in range(cfg.num_hidden_layers - 1)]
        mlp_q = [rf32((D,)) for _ in range(cfg.num_hidden_layers)]
        cp_q = {ip: rf32((4, D)) for ip in range(cfg.core_start, cfg.core_end)}

        model = Inkling2Model(
            cfg=cfg,
            embed_w=rbf16((cfg.vocab_size, D)),
            embed_norm_w=torch.ones((D,), dtype=torch.float32, device=dev),
            unembed_w=rbf16((cfg.vocab_size, D)),
            final_norm_w=torch.ones((D,), dtype=torch.float32, device=dev),
            attn_res_attn_q=attn_q,
            attn_res_mlp_q=mlp_q,
            attn_res_out_q=rf32((D,)),
            cross_pass_msg_q=cp_q,
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            device=dev,
        )

        cache = model.create_cache(max_ctx=32)
        logits_pf = model.forward([1, 5, 12, 7], cache, return_last_only=True)
        assert logits_pf.shape == (1, cfg.unpadded_vocab_size)
        assert torch.all(torch.isfinite(logits_pf))
        logits_dec = model.forward([9], cache, return_last_only=True)
        assert logits_dec.shape == (1, cfg.unpadded_vocab_size)
        assert torch.all(torch.isfinite(logits_dec))
        assert cache.seq_len == 5
    finally:
        pool.close()


def test_tiny_qwen4_prefill_and_decode():
    dev = get_device()
    rng = np.random.default_rng(123)
    cfg = Qwen4Config(
        hidden_size=128,
        num_hidden_layers=4,
        vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_value_head_dim=16,
        hc_count=4,
        hc_lowrank=32,
        indexer_budget=64,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ple_embed_dim=128,
        ple_layer_ids=(2,),
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
    )
    D, hc = cfg.hidden_size, cfg.hc_count
    HD = hc * D

    def rint8(out_d, in_d):
        q, s = quantize_int8_rowwise_np(rng.normal(0, 0.05, size=(out_d, in_d)).astype(np.float32))
        return Int8LinearWeights(
            torch.from_numpy(q).to(device=dev, dtype=torch.int8),
            torch.from_numpy(s).to(device=dev, dtype=torch.float32),
        )

    def rf32(shape):
        return torch.from_numpy(rng.normal(0, 0.05, size=shape).astype(np.float32)).to(device=dev, dtype=torch.float32)

    def rbf16(shape):
        return torch.from_numpy(rng.normal(0, 0.05, size=shape).astype(np.float32)).to(device=dev, dtype=torch.bfloat16)

    def make_hc(has_inject=True):
        return HcBlockWeights(
            hc_norm=torch.zeros((HD,), dtype=torch.float32, device=dev),
            down=rint8(cfg.hc_lowrank, HD),
            up=rint8(HD, cfg.hc_lowrank),
            inject=rint8(hc, HD) if has_inject else None,
        )

    layers = []
    for il in range(cfg.num_hidden_layers):
        is_full = cfg.is_full[il]
        if is_full:
            mp = {
                "q_proj": rint8(cfg.num_attention_heads * 2 * cfg.head_dim, D),
                "k_proj": rint8(cfg.num_key_value_heads * cfg.head_dim, D),
                "v_proj": rint8(cfg.num_key_value_heads * cfg.head_dim, D),
                "o_proj": rint8(D, cfg.num_attention_heads * cfg.head_dim),
                "q_norm": torch.zeros((cfg.head_dim,), dtype=torch.float32, device=dev),
                "k_norm": torch.zeros((cfg.head_dim,), dtype=torch.float32, device=dev),
                "ix_qk_proj": rint8((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, D),
                "ix_q_ln": torch.zeros((cfg.indexer_head_dim,), dtype=torch.float32, device=dev),
                "ix_k_ln": torch.zeros((cfg.indexer_head_dim,), dtype=torch.float32, device=dev),
            }
        else:
            qk_d = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            v_d = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            mp = {
                "in_proj_qkv": rint8(2 * qk_d + v_d, D),
                "in_proj_z": rint8(v_d, D),
                "out_proj": rint8(D, v_d),
                "in_proj_a": rbf16((cfg.linear_num_value_heads, D)),
                "in_proj_b": rbf16((cfg.linear_num_value_heads, D)),
                "conv1d": rf32((2 * qk_d + v_d, cfg.linear_conv_kernel_dim)),
                "A_log": rf32((cfg.linear_num_value_heads,)),
                "dt_bias": rf32((cfg.linear_num_value_heads,)),
                "gdn_norm": torch.ones((cfg.linear_key_head_dim,), dtype=torch.float32, device=dev),
            }
        ple_mod = None
        if cfg.has_ple(il):
            ple_mod = Qwen4PleWeights(
                key_proj=rint8(HD, cfg.ple_embed_dim),
                value_proj=rint8(D, cfg.ple_embed_dim),
                conv1d=rf32((HD, cfg.ple_conv_kernel_size)),
                norm_key=torch.zeros((HD,), dtype=torch.float32, device=dev),
                norm_query=torch.zeros((HD,), dtype=torch.float32, device=dev),
                norm_conv=torch.zeros((HD,), dtype=torch.float32, device=dev),
            )
        layers.append(
            Qwen4LayerTrunk(
                is_full=is_full,
                hc_attn=make_hc(True),
                hc_mlp=make_hc(True),
                mixer_params=mp,
                router_w=rbf16((cfg.num_experts, D)),
                sh_gate=rint8(cfg.shared_expert_intermediate_size, D),
                sh_up=rint8(cfg.shared_expert_intermediate_size, D),
                sh_down=rint8(D, cfg.shared_expert_intermediate_size),
                sh_gate_w=rf32((D,)),
                ple=ple_mod,
            )
        )

    layout = qwen4_expert_layout(D, cfg.moe_intermediate_size)
    slot_rows, slot_cols = layout["slot_shape"]
    pool = TpuSyncExpertPool(
        num_layers=cfg.num_hidden_layers,
        num_experts_per_layer=cfg.num_experts,
        slot_shape=(slot_rows, slot_cols),
        hbm_slots=12,
        use_tpu_sync=True,
        device=dev,
    )
    try:
        for il in range(cfg.num_hidden_layers):
            for e in range(cfg.num_experts):
                gu = rng.normal(0, 0.05, size=(2 * cfg.moe_intermediate_size, D)).astype(np.float32)
                dn = rng.normal(0, 0.05, size=(D, cfg.moe_intermediate_size)).astype(np.float32)
                pool.populate_expert(pool.global_id(il, e), pack_qwen4_expert_int4_g64(gu, dn, layout))
        pool.finalize_loading()

        emb_q, emb_s = quantize_int8_rowwise_np(rng.normal(0, 0.05, size=(cfg.vocab_size, D)).astype(np.float32))
        model = Qwen4Model(
            cfg=cfg,
            embed_q=torch.from_numpy(emb_q).to(device=dev, dtype=torch.int8),
            embed_scale=torch.from_numpy(emb_s).to(device=dev, dtype=torch.float32),
            lm_head=rint8(cfg.vocab_size, D),
            final_mixer=make_hc(False),
            layers=layers,
            expert_pool=pool,
            expert_layout=layout,
            ple_table=DummyPleTable(cfg),
            device=dev,
        )

        cache = model.create_cache(max_ctx=32)
        logits_pf = model.forward([2, 10, 20, 30], cache, return_last_only=True)
        assert logits_pf.shape == (1, cfg.vocab_size)
        assert torch.all(torch.isfinite(logits_pf))
        logits_dec = model.forward([40], cache, return_last_only=True)
        assert logits_dec.shape == (1, cfg.vocab_size)
        assert torch.all(torch.isfinite(logits_dec))
        assert cache.seq_len == 5
    finally:
        pool.close()
