# Siphon

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/windmaple/Siphon/blob/main/notebooks/siphon_colab_tpu_v5e.ipynb)

Tiered Mixture-of-Experts (MoE) and dense-slab inference engine for Cloud TPU powered by **TorchTPU (`torch_tpu`)** and **[google/tpu-sync](https://github.com/google/tpu-sync)** (`tpu-sync-torch`).

Siphon runs frontier sparse MoE and large dense models (up to 159B / 121 GiB on disk) on a single 16 GiB Cloud TPU `v5e-1` chip by combining three storage tiers:

1. **Tier 1 - TPU HBM (hot working set)**: Dense model trunk, KV/recurrent states, and a fixed-capacity unified cross-layer LRU/MRU slab pool (`(hbm_slots, slot_rows, 128)` `int32`, 4 KiB tile-aligned for TPU v5e).
2. **Tier 2 - Pinned host DRAM via `google/tpu-sync`**: Warm experts and dense FFN slabs live in `tpu-sync-torch`'s DMA-mapped host slab (`KVCacheManager`, up to 21 GiB `/dev/shm`). HBM cache misses stream into victim HBM slots via coalesced zero-copy PJRT H2D DMA (`manager.h2d(...).Await()`) at **13.1-14.1 GB/s**.
3. **Tier 3 - Persistent SSD (`~/models` 2 TB + `~/data` 500 GiB)**: Full HuggingFace safetensors, GGUF, and S_K container checkpoints, plus on-demand SSD streaming (`os.pread`) for overflow experts and large Engram / Per-Layer Embedding (PLE) tables (Qwen4 41 GB PLE, Hy4-Flash Q8 Engram).

## Supported models (10 verified)

1. **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, HF safetensors): 40 layers (30 Gated DeltaNet + 10 QSA Full Attention with block-4 sparse indexer), Hyper-Connections, SSD-streamed 16-head bigram/trigram PLE table, 256 INT4-g64 experts/layer (top-8).
2. **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`, HF safetensors): 24 physical layers expanded to 48 virtual visits (3x looped core L6-L17), AttnRes depth mixing, cross-pass controllers, causal ShortConv, SWA-1024 + Global RelPos Sink GQA, dual native NVFP4 + MXFP8 `tpu-sync` expert pools, SITU activation, logit softcap 30.0.
3. **Qwen3.6-35B-A3B** (`unsloth/Qwen3.6-35B-A3B-GGUF`, `MXFP4_MOE`): 40 layers (Gated DeltaNet + full attention), 256 experts/layer (top-8).
4. **Ornith-1.5-35B-A3B** (`Q4_K_M` GGUF): 40 layers (`qwen35moe` family), 256 experts/layer (top-8).
5. **Meta-Muse-Glimmer-1.5-30B** (`Q4_K_M` GGUF): 52-layer dense transformer with MRU-evicted col-major INT4-g64 FFN slabs (`6` slices/layer) streamed via `tpu-sync-torch`.
6. **Qwen3.8-Flash-Next** (`Q2_0` GGUF): 3-tier SSD-overflow `qwen4exp` MoE with 512 experts/layer.
7. **Mistral-5-NemoChonk-Nano** (HF safetensors `MXFP4`): 3-tier SSD-overflow MoE with native Tekken tokenizer.
8. **Ling-3.2-Air** (`S_K` container `SQ-96`): 42 layers (35 KDA linear attention + 7 absorbed MLA), 512 group-routed SmoothQuant + FWHT-128 experts/layer (top-8), 3-tier SSD overflow.
9. **Tencent-Hy4-Flash** (`S_K` container `SQ-64` + `Engram-Q8`): 42 layers, 4-stream iHC, SWA + Sparse MLA with learnable sinks, 4 signed-INT8 Engram SSD modules, 512 SmoothQuant latent MoE experts/layer (top-8).
10. **Gemma-4-31B-it** (`unsloth/gemma-4-31B-it-GGUF` `Q4_K_M` and HF `google/gemma-4-31B-it` safetensors): 60 layers (5:1 SWA-1024 / full `attention_k_eq_v`), proportional RoPE (`partial_rotary_factor=0.25`, `head_dim=512`), QK-norm + weightless V-norm, 4-norm + `layer_scalar`, tied chunked INT4-g64 embeddings/`lm_head`, logit softcap 30.0, and 360 MRU-evicted GeGLU FFN slabs (`6` slices/layer, 11.05 GiB total in Tier-2 host DRAM).

## Architecture overview

```text
+-----------------------------------------------------------------------+
|  TPU v5e-1 HBM (16 GiB) - TorchTPU (torch_tpu)                        |
|  - Dense trunk (tile-dense 2D INT8 / INT4-g64) + KV / recurrent state |
|  - Unified cross-layer LRU/MRU slab pool (5.0-7.0 GiB HBM)            |
+-----------------------------------------------------------------------+
                     ^
                     |  Zero-copy PJRT H2D DMA (13.1-14.1 GB/s)
                     |  via google/tpu-sync (tpu-sync-torch)
                     v
+-----------------------------------------------------------------------+
|  Host DRAM (/dev/shm DMA-mapped slab via tpu-sync-torch, up to 21 GB) |
|  - Warm routed experts & dense FFN slabs (INT4-g64 / NVFP4 / MXFP8)   |
|  - 24-core C++ OpenMP dequant / FWHT-128 / repacking on cold miss     |
+-----------------------------------------------------------------------+
                     ^
                     |  On-demand Tier-3 SSD os.pread (overflow + PLE)
                     v
+-----------------------------------------------------------------------+
|  Persistent SSDs (~/models 2 TB + ~/data 500 GiB)                     |
|  - HF safetensors, GGUF, and S_K checkpoints + Engram/PLE tables      |
+-----------------------------------------------------------------------+
```

## Installation

```bash
source ~/data/venv-torch/bin/activate
pip install torch-tpu tpu-sync-torch safetensors tokenizers gguf zstandard fastapi uvicorn pytest
# Optional: Tokamax Pallas Mosaic TPU kernels (used automatically for ragged_dot MoE prefill on TPU v5e)
pip install "tokamax>=0.0.19"
pip install -e .
```

## Performance optimizations (Mosaic TPU Pallas + Tokamax + TorchTPU `torch.compile` + async `tpu-sync` DMA)

Siphon defaults to `SIPHON_PRECISION=fast` (BF16 MXU matmuls & BF16 KV caches with FP32 norms, routers, and GDN/GDP/KDA states) while `siphon parity` automatically switches to `SIPHON_PRECISION=parity` (IEEE-FP32 `highest` precision) for strict bit-level CPU-vs-TPU verification.

Key optimizations in `siphon/kernels.py`, `siphon/tpu_sync_pool.py`, `siphon/quant.py`, and `siphon/engine.py`:

- **Universal zero-waste col-major Mosaic TPU Pallas VMEM kernels** (`torch.tpu.pallas.jax_op`): Packs experts and dense FFN slabs in TPU v5e `(8, 128)` col-major layout (`C = gcd(m1_rows, m2_rows)`) with load-time DMA pre-tiling (`TpuSyncExpertPool._maybe_tile_for_dma`, 0.00-0.09% HBM overhead), double-buffered `pltpu.make_async_copy` weight ring buffers in VMEM, and fused dequant+matmul+activation epilogues across **INT4-g64 MoE** (including SmoothQuant `inv_sxd` for Ling-3.2-Air & Hy4-Flash), **single-load INT4-g64 dense slabs** (Gemma-4-31B GeGLU & Muse-Glimmer-30B SwiGLU), **OCP MXFP4 MoE** (NemoChonk-Nano), and **NVFP4 / MXFP8 MoE** (Inkling-2-Mini).
- **Custom Pallas VMEM col-major GEMV (`lm_head`)**: Pipelined VMEM INT8 (`~580 GB/s`, 2.8x faster) and col-major INT4-g64 (`~312 GB/s`, 3.0x faster on Gemma-4-31B tied `262144 x 5376` unembed) decode GEMV kernels built with the `google-pytorch/tpu-agent-suite` hardware-first Pallas workflow.
- **Pinned HBM prefix + zero-D2H-sync whole-layer decode**: Permanently pins hot prefix layers in HBM (`pinned_slots`: 1,536 Core experts on Inkling-2-Mini, 21/40 layers on Qwen3.6 & Ornith-1.5, 19/40 layers on Qwen4-35B-A3B) and fuses Attention/GDN + Router + Shared Expert + Pallas MoE + Residual into single-graph zero-D2H-sync TPU decode executions.
- **Whole-block `torch.compile(backend="tpu")`**: Fuses full Attention/MLA/DSA blocks, GDN/GDP/KDA linear-attention blocks, Router+SharedExpert blocks, AttnRes depth mixing & loop controllers, and 4-stream HC/iHC blocks into compact XLA graphs.
- **Chunkwise parallel WY-representation GDN & compiled GDP/KDA scans**: Replaces sequential Python token loops across Qwen3.6, Ornith-1.5, Qwen4, Qwen3.8, Mistral-5-NemoChonk-Nano (3-Householder GDP), and Ling-3.2-Air (KDA) with compiled chunked prefill and single-step decode graphs.
- **Padded single-pass prefill (`valid_len`) & BF16 KV caches**: Pads prompt tails (`rem <= 64`) to static power-of-2 buckets with masked state updates so prompts execute in 1 forward pass, and stores KV caches in BF16 in `fast` mode (saving >1 GiB HBM on Gemma-4-31B for additional resident FFN slabs).
- **Async double-buffered `tpu-sync` H2D prefetching**: Overlaps `manager.h2d(...)` DMA for layer `il + 1` behind layer `il` FFN compute on dense-slab models (Gemma-4, Glimmer), achieving **18.7-19.3 GB/s** effective overlapped H2D throughput.
- **On-TPU greedy `argmax` & 8-worker Tier-3 SSD loader**: Eliminates 1 MB/step D2H logits copies during greedy decode and parallelizes cold SSD expert loading.

Runtime knobs:
- `SIPHON_PRECISION=fast|parity` (default `fast`; `siphon parity` forces `parity`).
- `SIPHON_RAGGED_DOT=auto|tokamax|torch|off` (default `auto` -> Tokamax Pallas `ragged_dot` fallback for row-major layouts).
- `SIPHON_COMPILE=1|0` (default `1` in `fast` mode).

### Verified benchmarks on Cloud TPU v5e-1 (all 10 models)

Measured on a single `v5litepod-1` chip (16 GiB HBM, `SIPHON_PRECISION=fast` with Mosaic TPU Pallas VMEM kernels, custom Pallas `lm_head` GEMV, pinned-layer whole-layer decode, whole-block `torch.compile(backend="tpu")`, and `tpu-sync-torch` H2D DMA) on the standard `siphon bench` 64-token prompt (`temperature=0.0`):

| # | Model | Size (total / active, disk) | Architecture & tiering | Prefill | Decode | Notes / DMA telemetry |
| -: | :--- | :--- | :--- | ---: | ---: | :--- |
| 1 | **Qwen3.6-35B-A3B** | 35B / 3B active (21 GB) | 40L GDN+MoE (Pallas INT4-g64, Tier 1-2) | **190.2 tok/s** | **26.57 tok/s** | 97.3% HBM hit (21/40 layers pinned), 9.8-13.7 GB/s H2D |
| 2 | **Ornith-1.5-35B-A3B** | 35B / 3B active (21 GB) | 40L GDN+MoE (Pallas INT4-g64, Tier 1-2) | **188.8 tok/s** | **25.89 tok/s** | 95.7% HBM hit (21/40 layers pinned), 10.6-13.8 GB/s H2D |
| 3 | **Inkling-2-Mini** | 26.4B / 5.4B eff. active (19 GB) | 24Lx3 Looped MoE (Pallas NVFP4+MXFP8) | **47.50 tok/s** | **22.95 tok/s** | 99.1% NVFP4 (1536 pinned) / 85.3% MXFP8 hit; 13.3-13.8 GB/s H2D |
| 4 | **Qwen4-35B-A3B** | 35B (+20B PLE) / 3B active (106 GB) | 40L HC+PLE+GDN MoE (Pallas INT4-g64) | **89.9 tok/s** | **16.24 tok/s** | 90.4% HBM hit (19/40 layers pinned), 12.0 GB/s H2D, 41 GB SSD PLE |
| 5 | **Gemma-4-31B-it** | 31B dense (18 GB) | 60L Dense 6-Slab GeGLU (Pallas INT4-g64) | **95.3 tok/s** | **5.04 tok/s** | 86.0% HBM hit (314/360 slabs), 19.3 GB/s async H2D, Pallas INT4 `lm_head` |
| 6 | **Meta-Muse-Glimmer-1.5-30B** | 30B dense (15 GB) | 52L Dense 6-Slab SwiGLU (Pallas INT4-g64) | **191.4 tok/s** | **3.47 tok/s** | 70.2% HBM hit (228/312 slabs), 18.7 GB/s async H2D, Pallas INT8 `lm_head` |
| 7 | **Qwen3.8-Flash-Next** | 125B (+51B PLE) / 6B active (62 GB) | 48L HC+GDN MoE (Pallas INT4-g64, Tier 1-3) | **26.5 tok/s** | **2.34 tok/s**† | 69.4% HBM hit, 13.1 GB/s H2D; warm Host DRAM decode ~8.25 tok/s |
| 8 | **Ling-3.2-Air** | 128B / 4.4B active (81 GB) | 42L KDA+MLA MoE (Pallas INT4-g64+SQ, Tier 1-3) | **30.2 tok/s** | **1.95 tok/s**† | 64.0% HBM hit, 13.0 GB/s H2D; warm Host DRAM decode ~10.36 tok/s |
| 9 | **Mistral-5-NemoChonk-Nano** | 95.2B / 6.7B active (59 GB) | 40B GDP+DSA MoE (Pallas MXFP4, Tier 1-3) | **29.4 tok/s** | **1.91 tok/s**† | 72.2% HBM hit, 13.0 GB/s H2D; warm Host DRAM decode ~12.65 tok/s |
| 10 | **Tencent-Hy4-Flash** | 159B (+Engram) / ~8B active (121 GB) | 42L iHC+Engram+MLA MoE (Pallas INT4-g64+SQ) | **2.4 tok/s** | **1.48 tok/s** | 49.8% HBM hit, 13.7 GB/s H2D; 56.2 GB SSD @ 1.37 GB/s |

† Includes 19.6-28.4s of one-time cold Tier-3 SSD reads (`2,469-3,251` experts) populating Tier-2 Host DRAM over 64 newly generated tokens; warm Host DRAM decode (excluding one-time SSD population) runs at **8.25-12.65 tok/s**.

## Usage

Run a single prompt or benchmark:

```bash
# Gemma 4 31B (GGUF Q4_K_M or HF safetensors directory)
siphon bench \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 9.0 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."

# Qwen3.6-35B-A3B / Ornith-1.5-35B-A3B (21 pinned layers, zero-D2H-sync decode)
siphon bench \
  --model-dir ~/data/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-MXFP4_MOE.gguf \
  --hbm-expert-gb 11.0 \
  --max-ctx 1024 \
  --max-tokens 64

# Qwen4-35B-A3B (19 pinned layers, SSD PLE)
siphon bench \
  --model-dir ~/data/models/Qwen4-35B-A3B \
  --cache-dir ~/data/models/Qwen4-35B-A3B-cache \
  --hbm-expert-gb 10.0 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."

# Inkling-2-Mini (native NVFP4 + MXFP8, pinned Looped Core)
siphon bench \
  --model-dir ~/data/models/Inkling-2-Mini \
  --hbm-expert-gb 11.0 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."
```

Run the 50-prompt medium-complexity correctness suite (`eval50`):

```bash
siphon eval50 \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 6.0 \
  --max-ctx 1536 \
  --reasoning-effort 1.0 \
  --label Gemma-4-31B-it \
  --output-json eval50_results/11_gemma4_31b.json
```

Run teacher-forced layer-by-layer CPU vs TPU numerical parity (`siphon parity`, modeled on `google-pytorch/tpu-agent-suite`):

```bash
siphon parity \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 6.0 \
  --label Gemma-4-31B-it \
  --output-json parity_results/11_gemma4_31b.json
```

Start an OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`):

```bash
siphon serve \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 6.0 \
  --host 0.0.0.0 \
  --port 8080
```

Run tests:

```bash
pytest -v tests/
```

## Verified 50-prompt correctness results on Cloud TPU v5e-1

All 10 models were verified end-to-end on a single `v5litepod-1` chip (16 GiB HBM, 24 vCPUs, 47 GiB host RAM, greedy decoding) using the 50-prompt medium-complexity correctness suite (`siphon/eval_suite.py`: 10 math, 8 logic, 10 coding, 8 knowledge, 7 science, 7 structured). Raw JSON logs for all 10 runs are stored in `eval50_results/`.

| # | Model | Format | Tiering backend | Score | Math | Logic | Coding | Knowl. | Sci. | Struct. | Decode | HBM hit | `tpu-sync` H2D DMA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Qwen3.6-35B-A3B**\* | GGUF MXFP4_MOE | `tpu_sync_dma` | **50/50 (100.0%)** | 10/10 | 8/8 | 10/10 | 8/8 | 7/7 | 7/7 | 14.50 tok/s | 88.6% | **11.1 GB/s** |
| 2 | **Gemma-4-31B-it**\* | GGUF Q4_K_M | `tpu_sync_dma` | **50/50 (100.0%)** | 10/10 | 8/8 | 10/10 | 8/8 | 7/7 | 7/7 | 1.55 tok/s | 54.2% | **19.4 GB/s** |
| 3 | **Ling-3.2-Air** | S_K SQ-96 | `tpu_sync_dma+ssd` | **48/50 (96.0%)** | 10/10 | 8/8 | 9/10 | 8/8 | 7/7 | 6/7 | 0.79 tok/s | 18.8% | **13.9 GB/s** |
| 4 | **Qwen4-35B-A3B** | HF BF16 + PLE | `tpu_sync_dma` | **46/50 (92.0%)** | 10/10 | 5/8 | 10/10 | 8/8 | 7/7 | 6/7 | 1.27 tok/s | 78.9% | **13.1 GB/s** |
| 5 | **Tencent-Hy4-Flash** | S_K SQ-64 + Engram | `tpu_sync_dma+ssd` | **46/50 (92.0%)** | 9/10 | 6/8 | 10/10 | 8/8 | 7/7 | 6/7 | 0.35 tok/s | 11.0% | **14.0 GB/s** |
| 6 | **Meta-Muse-Glimmer-1.5-30B** | GGUF Q4_K_M | `tpu_sync_dma` | **44/50 (88.0%)** | 10/10 | 5/8 | 8/10 | 8/8 | 7/7 | 6/7 | 0.19 tok/s | 47.7% | **14.1 GB/s** |
| 7 | **Inkling-2-Mini** | HF NVFP4 + MXFP8 | `tpu_sync_dma` | **43/50 (86.0%)** | 10/10 | 6/8 | 7/10 | 8/8 | 7/7 | 5/7 | 0.25 tok/s | 74.1% / 63.7% | **13.8-14.0 GB/s** |
| 8 | **Ornith-1.5-35B-A3B** | GGUF Q4_K_M | `tpu_sync_dma` | **41/50 (82.0%)** | 9/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 1.93 tok/s | 78.4% | **13.1 GB/s** |
| 9 | **Mistral-5-NemoChonk-Nano** | HF MXFP4 | `tpu_sync_dma+ssd` | **41/50 (82.0%)** | 8/10 | 6/8 | 8/10 | 8/8 | 7/7 | 4/7 | 0.86 tok/s | 29.0% | **13.9 GB/s** |
| 10 | **Qwen3.8-Flash-Next** | GGUF Q2_0 | `tpu_sync_dma+ssd` | **40/50 (80.0%)** | 8/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 0.74 tok/s | 23.4% | **13.8 GB/s** |

\* Run with `--reasoning-effort 1.0` (enabling each model's native thinking channel: `<think>` on Qwen3.6-35B-A3B and `<|think|>` / `<|channel>thought` on Gemma-4-31B-it) and `SIPHON_PRECISION=fast`.

All 10 models also passed the single-prompt verification benchmark (`"What is the capital of France? Answer in one short sentence."` -> `"The capital of France is Paris."`), with XLA compilation cache hit rates of **99.7-99.9%** and `tpu-sync` H2D DMA bandwidth of **13.1-14.1 GB/s**.

## Layer-by-layer CPU vs TPU activation parity

Siphon implements the teacher-forced layer-by-layer numerical parity workflow from `google-pytorch/tpu-agent-suite` (`siphon/parity.py`, `siphon parity`):

1. **Frozen probe (`probe.json` + `probe.safetensors`)**: Tokenizes the prompt once and locks `input_ids` with a 16-char SHA-256 `probe_sha256` digest so both captures prove identical inputs.
2. **Isolated two-process capture**: Runs the `reference` capture on pure CPU (`SIPHON_FORCE_CPU=1`, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, verifying `torch_tpu_imported=False`) and the `candidate` capture on Cloud TPU v5e-1 (`device="tpu"`, `torch_tpu_imported=True`, `tpu-sync-torch` active), recording every layer output via zero-overhead `record_layer(...)` hooks plus full-sequence teacher-forced logits (`return_last_only=False`).
3. **Scale-free FP32 grading**: Upcasts every layer tensor and logits to FP32, computes `max_rel = max_abs / max(|ref|.max(), 1e-6)` (strict 5.0% `tpu-agent-suite` threshold), `rms`, `float64` `cos_sim`, and margin-aware `top-1 agree` (`tie_gap = max(2 * logits_rms, 1e-3)`).

Note: These runs are `hardware_parity` comparisons (same quantized checkpoint on CPU pure PyTorch vs TPU `torch_tpu` + `tpu-sync-torch` DMA), verifying that TPU lowering, quantization/dequantization kernels, and 3-tier `tpu-sync` DMA transfers introduce no structural or corruption bugs. With IEEE-FP32 activations (`torch.set_float32_matmul_precision("highest")`), VPU FP32 reductions, and FP32 KV caches, **all 10/10 models strictly pass (<5%)** on single-prompt parity (`462/462` layers/visits/gates, `392/392 = 100.0%` top-1 agreement, `0` real disagreements). Raw per-layer JSON reports are stored in `parity_results/` (single-prompt) and `parity50_results/` (50-prompt `EVAL_SUITE_50`).

### Single-prompt layer-by-layer parity (10/10 strict PASS)

| # | Model | Layers `<5%` | Worst layer (`max_rel`) | Logits `max_rel` | Logits `rms` | Logits `cos_sim` | Top-1 agree | Real disag. | Strict 5% verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Meta-Muse-Glimmer-1.5-30B** | **53/53** | `layer.51` (`0.00000`) | `0.00000` | `0.00002` | **1.000000** | **128/128 (100.0%)** | **0** | **PASS** |
| 2 | **Tencent-Hy4-Flash** | **43/43** | `layer.40` (`0.00000`) | `0.00000` | `0.00001` | **1.000000** | **39/39 (100.0%)** | **0** | **PASS** |
| 3 | **Qwen3.8-Flash-Next** | **49/49** | `layer.46` (`0.00001`) | `0.00000` | `0.00001` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 4 | **Qwen3.6-35B-A3B** | **41/41** | `layer.31` (`0.00001`) | `0.00001` | `0.00001` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 5 | **Ling-3.2-Air** | **43/43** | `layer.41` (`0.00002`) | `0.00001` | `0.00002` | **1.000000** | **35/35 (100.0%)** | **0** | **PASS** |
| 6 | **Ornith-1.5-35B-A3B** | **41/41** | `layer.37` (`0.00002`) | `0.00002` | `0.00002` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 7 | **Inkling-2-Mini** | **49/49** | `visit.06.layer.06` (`0.00002`) | `0.00003` | `0.00008` | **1.000000** | **32/32 (100.0%)** | **0** | **PASS** |
| 8 | **Qwen4-35B-A3B** | **41/41** | `layer.32` (`0.00007`) | `0.00014` | `0.00041` | **1.000000** | **27/27 (100.0%)** | **0** | **PASS** |
| 9 | **Gemma-4-31B-it** | **61/61** | `layer.59` (`0.00174`) | `0.00497` | `0.01129` | **0.999999** | **27/27 (100.0%)** | **0** | **PASS** |
| 10 | **Mistral-5-NemoChonk-Nano** | **41/41** | `block.22` (`0.03536`) | `0.01741` | `0.02808` | **0.999948** | **20/20 (100.0%)** | **0** | **PASS** |

### 50-prompt layer-by-layer parity (`--eval50-prompts`, 27,553 positions)

Across all 500 prompt evaluations (`50` prompts x `10` models), **492/500 (98.4%) prompts strictly pass (<5%)**, with **27,542/27,553 (99.96%) top-1 agreement** and only **5 real disagreements** total (`0` on 8/10 models):

| # | Model | Prompts `<5%` | Layers `<5%` | Worst layer (`max_rel`) | Logits `max_rel` | Logits `rms` | Logits `cos_sim` | Top-1 agree | Real disag. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Meta-Muse-Glimmer-1.5-30B** | **50/50** | **53/53** | `layer.51` (`0.00000`) | `0.00000` | `0.00002` | **1.000000** | **6400/6400 (100.0%)** | **0** |
| 2 | **Gemma-4-31B-it** | **50/50** | **61/61** | `layer.58` (`0.00004`) | `0.00013` | `0.00004` | **1.000000** | **2312/2312 (100.0%)** | **0** |
| 3 | **Qwen3.8-Flash-Next** | **50/50** | **49/49** | `layer.42` (`0.01447`) | `0.01716` | `0.00716` | **0.999946** | **2270/2271 (100.0%)** | **0** |
| 4 | **Qwen3.6-35B-A3B** | **50/50** | **41/41** | `layer.32` (`0.02556`) | `0.04987` | `0.01340` | **0.999602** | **2269/2271 (99.9%)** | **0** |
| 5 | **Inkling-2-Mini** | 49/50 | 48/49 | `visit.47.layer.23` (`0.05339`) | `0.03108` | `0.00733` | **0.999994** | **2462/2462 (100.0%)** | **0** |
| 6 | **Mistral-5-NemoChonk-Nano** | 49/50 | **41/41** | `block.22` (`0.02592`) | `0.05999` | `0.00868` | **0.999908** | **1839/1839 (100.0%)** | **0** |
| 7 | **Tencent-Hy4-Flash** | 49/50 | 35/43 | `layer.40` (`0.08349`) | `0.05748` | `0.00866` | **0.999782** | **2781/2781 (100.0%)** | **0** |
| 8 | **Qwen4-35B-A3B** | 49/50 | 30/41 | `layer.28` (`0.06807`) | `0.10199` | `0.02739` | **0.996064** | 2244/2247 (99.9%) | 2 |
| 9 | **Ornith-1.5-35B-A3B** | 48/50 | **41/41** | `layer.36` (`0.01958`) | `0.07191` | `0.01465` | **0.999707** | **2271/2271 (100.0%)** | **0** |
| 10 | **Ling-3.2-Air** | 48/50 | 32/43 | `layer.39` (`0.18807`) | `0.12418` | `0.03960` | **0.997160** | 2694/2699 (99.8%) | 3 |

Note: The 8 single-prompt outliers across the 500 runs occur exclusively in sparse MoE models when a `~1e-6` IEEE-FP32 rounding difference flips a discrete top-k expert router tie on one token in one of 50 prompts; all dense models (`Meta-Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it`) achieve `50/50` strict pass with `cos_sim = 1.000000` and `0` disagreements across `8,712` token positions.

## Project layout

- `siphon/kernels.py` - High-performance TPU v5e kernels: Mosaic TPU Pallas VMEM-fused col-major INT4-g64 (MoE, SmoothQuant `inv_sxd`, single-load dense slabs), OCP MXFP4, and NVFP4/MXFP8 kernels, custom Pallas VMEM INT8 & INT4-g64 `lm_head` GEMV, zero-D2H-sync pinned-layer whole-layer decode, whole-block `torch.compile(backend="tpu")` Attention/GDN/FFN/MLA/KDA/Inkling-2 kernels, and chunkwise parallel WY-GDN.
- `siphon/tpu_sync_pool.py` - 3-tier unified cross-layer LRU/MRU `TpuSyncExpertPool` (TPU HBM <-> `tpu-sync-torch` Host DRAM <-> parallel 8-worker SSD) with `(8, 128)` physical tile pre-tiling, pinned HBM prefix slots, async double-buffered `prefetch_async()` / `await_prefetch()`, and `TpuSyncKVOffloader`.
- `siphon/quant.py` - TPU v5e tile alignment, rowwise INT8, tile-dense 2D INT4-g64 with optional SmoothQuant `inv_sxd` activation scaling, and branchless VPU NVFP4 / MXFP8 / MXFP4 decoders.
- `siphon/gguf_io.py`, `siphon/sk_container_io.py`, `siphon/safetensors_io.py` - Readers for GGUF, 6-section S_K containers, and sharded safetensors checkpoints.
- `siphon/csrc/` - 24-core OpenMP C++ dequantization and FWHT-128 host kernels.
- `siphon/models/` - TorchTPU implementations for all 10 models (`qwen4.py`, `inkling2.py`, `qwen36.py`, `glimmer.py`, `nemochonk.py`, `ling32.py`, `hy4flash.py`, `gemma4.py`) with zero-overhead `record_layer(...)` parity hooks.
- `siphon/engine.py` - Unified auto-detecting inference engine, padded single-pass & binary-bucket prefill chunking, on-TPU greedy argmax, tokenizer loaders, and native chat templates.
- `siphon/parity.py` - Teacher-forced layer-by-layer CPU vs TPU numerical parity harness (`siphon parity`).
- `siphon/eval_suite.py` - 50-prompt medium-complexity correctness benchmark (`siphon eval50`).
- `siphon/server.py`, `siphon/cli.py` - FastAPI OpenAI-compatible server and CLI (`download`, `run`, `bench`, `eval50`, `parity`, `serve`).
- `eval50_results/`, `parity_results/`, `parity50_results/` - Raw JSON logs for 50-prompt correctness and layer-by-layer parity runs.
- `notebooks/siphon_colab_tpu_v5e.ipynb` - End-to-end Google Colab TPU v5e-1 walkthrough notebook (installation, model picker, `SiphonEngine`, multi-turn chat, `siphon parity`, `siphon eval50`, and `siphon serve`).
- `tests/` - Unit and integration tests (`test_core.py`, `test_models.py`, `test_gemma4.py`, `test_kernels.py`, `test_parity.py` - 41/41 passing on TPU v5e-1).
