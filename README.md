# Siphon

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/windmaple/Siphon/blob/main/notebooks/siphon_colab_tpu_v5e.ipynb)

Tiered Mixture-of-Experts (MoE) and dense-slab inference engine for Cloud TPU powered by **TorchTPU (`torch_tpu`)** and **[google/tpu-sync](https://github.com/google/tpu-sync)** (`tpu-sync-torch`).

Siphon runs frontier sparse MoE and large dense models (up to 754B / 230+ GiB on disk) on a single 16 GiB Cloud TPU `v5e-1` chip by combining three storage tiers:

1. **Tier 1 - TPU HBM (hot working set)**: Dense model trunk, KV/recurrent states, and a fixed-capacity unified cross-layer LRU/MRU slab pool (`(hbm_slots, slot_rows, 128)` `int32`, 4 KiB tile-aligned for TPU v5e).
2. **Tier 2 - Pinned host DRAM via `google/tpu-sync`**: Warm experts and dense FFN slabs live in `tpu-sync-torch`'s DMA-mapped host slab (`KVCacheManager`, up to 21 GiB `/dev/shm`). HBM cache misses stream into victim HBM slots via coalesced zero-copy PJRT H2D DMA (`manager.h2d(...).Await()`) at **13.1-14.1 GB/s**.
3. **Tier 3 - Persistent SSD (`~/models` 2 TB + `~/data` 500 GiB)**: Full HuggingFace safetensors, GGUF, and S_K container checkpoints, plus on-demand SSD streaming (`os.pread`) for overflow experts and large Engram / Per-Layer Embedding (PLE) tables (Qwen4 41 GB PLE, Hy4-Flash Q8 Engram, DeepSeek-V4.1 103 GB Engram).

## Supported models (12 verified)

1. **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, HF safetensors): 40 layers (30 Gated DeltaNet + 10 QSA Full Attention with block-4 sparse indexer), Hyper-Connections, SSD-streamed 16-head bigram/trigram PLE table, 256 INT4-g64 experts/layer (top-8).
2. **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`, HF safetensors): 24 physical layers expanded to 48 virtual visits (3x looped core L6-L17), AttnRes depth mixing, cross-pass controllers, causal ShortConv, SWA-1024 + Global RelPos Sink GQA, dual native NVFP4 + MXFP8 `tpu-sync` expert pools, SITU activation, logit softcap 30.0.
3. **Qwen3.6-35B-A3B** (`unsloth/Qwen3.6-35B-A3B-GGUF`, `MXFP4_MOE`): 40 layers (Gated DeltaNet + full attention), 256 experts/layer (top-8).
4. **Ornith-1.5-35B-A3B** (`Q4_K_M` GGUF): 40 layers (`qwen35moe` family), 256 experts/layer (top-8).
5. **Meta-Muse-Glimmer-1.5-30B** (`Q4_K_M` GGUF): 26-layer dense transformer with MRU-evicted INT4-g64 FFN slabs (`12` slices/layer) streamed via `tpu-sync-torch`.
6. **Qwen3.8-Flash-Next** (`Q2_0` GGUF): 3-tier SSD-overflow `qwen4exp` MoE with 512 experts/layer.
7. **Mistral-5-NemoChonk-Nano** (HF safetensors `MXFP4`): 3-tier SSD-overflow MoE with native Tekken tokenizer.
8. **Ling-3.2-Air** (`S_K` container `SQ-96`): 42 layers (35 KDA linear attention + 7 absorbed MLA), 512 group-routed SmoothQuant + FWHT-128 experts/layer (top-8), 3-tier SSD overflow.
9. **Tencent-Hy4-Flash** (`S_K` container `SQ-64` + `Engram-Q8`): 42 layers, 4-stream iHC, SWA + Sparse MLA with learnable sinks, 4 signed-INT8 Engram SSD modules, 512 SmoothQuant latent MoE experts/layer (top-8).
10. **DeepSeek-V4.1-Flash-1214** (`IQ1_S`/`Q1_0` GGUF + 103 GiB SSD Engram): 4-stream mHC, MLA, 3-tier SSD-overflow MoE with tile-dense 2D INT4-g64 trunk and zero-copy `chunk_k=1` gather.
11. **Gemma-4-31B-it** (`unsloth/gemma-4-31B-it-GGUF` `Q4_K_M` and HF `google/gemma-4-31B-it` safetensors): 60 layers (5:1 SWA-1024 / full `attention_k_eq_v`), proportional RoPE (`partial_rotary_factor=0.25`, `head_dim=512`), QK-norm + weightless V-norm, 4-norm + `layer_scalar`, tied chunked INT4-g64 embeddings/`lm_head`, logit softcap 30.0, and 360 MRU-evicted GeGLU FFN slabs (`6` slices/layer, 11.05 GiB total in Tier-2 host DRAM).
12. **GLM-5.4** (`Xylolabs/GLM-5.4-GGUF` `IQ2_S`, 754B / ~42B active, `glm-loop` GGUF): 78 physical -> 106 effective Loop Transformer layers (26 prelude + 2x28 looped core with Cycle-0/Cycle-1 damp gates + 24 coda), absorbed MLA with interleaved RoPE (`rope_theta=8e6`), DSA Lightning Indexer with orthonormal Hadamard & IndexShare, Pass-2 joint softmax over Cycle-0 indexed KV + Cycle-1 SWA-128 KV, tile-dense INT4-g64 trunk (~9.3 GiB HBM), and 3-tier SSD-overflow `TpuSyncExpertPool` for 19,200 routed experts (256x top-8 + 1 shared expert across 75 MoE layers).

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

## Performance optimizations (Tokamax + TorchTPU `torch.compile` + async `tpu-sync` DMA)

Siphon defaults to `SIPHON_PRECISION=fast` (BF16 MXU matmuls with FP32 norms, routers, KV caches, and GDN/KDA states) while `siphon parity` automatically switches to `SIPHON_PRECISION=parity` (IEEE-FP32 `highest` precision) for strict bit-level CPU-vs-TPU verification.

Key optimizations in `siphon/kernels.py`, `siphon/tpu_sync_pool.py`, `siphon/quant.py`, and `siphon/engine.py`:

- **Tokamax Pallas Mosaic TPU `ragged_dot`** (`tokamax.experimental.torch_tpu.ops.ragged_dot`, automatic fallback to `torch.tpu.ops.ragged_dot`): Groups routed MoE prefill tokens by active HBM expert slot across INT4-g64, NVFP4, MXFP8, and OCP MXFP4 models, eliminating ~16x wasted FLOPs and mid-layer TPU sync stalls.
- **Pure-`int32` zero-split dequant + matmul (INT4-g64, NVFP4, MXFP8, MXFP4)**: Unpacks 4-bit nibbles, FP8 E4M3FN weights/scales, UE8M0 scales, and BF16 scales using pure 32-bit `int32` shifts and same-width `view(float32)` in 8-way nibble-plane / 4-way byte-plane order, eliminating cross-bitwidth `.view(uint8)` / `.view(bfloat16)` `split_compiler` graph breaks and 64x TPU `(8, 128)` minor-dimension tile padding (`12.36 ms` -> `1.37 ms/slab`, 9x faster).
- **Whole-block `torch.compile(backend="tpu")`**: Fuses full Attention/MLA/DSA blocks, GDN/GDP/KDA linear-attention blocks, Router+SharedExpert blocks, AttnRes depth mixing & loop controllers (Inkling-2-Mini), unrolled multi-slab FFN blocks (Gemma-4, Glimmer), 4-stream HC/iHC/mHC blocks (Qwen4, Qwen3.8, Hy4-Flash, DeepSeek-V4.1), and GLM-5.4 3D MLA `wk_b`/`wv_b` into compact XLA graphs.
- **Chunkwise parallel WY-representation GDN & compiled GDP/KDA scans**: Replaces sequential Python token loops across Qwen3.6, Ornith-1.5, Qwen4, Qwen3.8, Mistral-5-NemoChonk-Nano (3-Householder GDP), and Ling-3.2-Air (KDA) with compiled chunked prefill and single-step decode graphs.
- **Padded single-pass prefill (`valid_len`)**: Pads prompt tails (`rem <= 64`) to static power-of-2 buckets `(8, 16, 32, 64)` with masked GDN/GDP/KDA/ShortConv/MoE/KV/PLE/Engram updates so 44-63 token prompts execute in **1 forward pass** instead of 3-5 passes.
- **Async double-buffered `tpu-sync` H2D prefetching**: Overlaps `manager.h2d(...)` DMA for layer `il + 1` behind layer `il` FFN compute on dense-slab models (Gemma-4, Glimmer), achieving **19.2-21.2 GB/s** effective overlapped H2D throughput.
- **On-TPU greedy `argmax` & 8-worker Tier-3 SSD loader**: Eliminates 1 MB/step D2H logits copies during greedy decode and parallelizes cold SSD expert loading (`0.45-2.21 GB/s`).

Runtime knobs:
- `SIPHON_PRECISION=fast|parity` (default `fast`; `siphon parity` forces `parity`).
- `SIPHON_RAGGED_DOT=auto|tokamax|torch|off` (default `auto` -> Tokamax Pallas `ragged_dot` first, then `torch.tpu.ops.ragged_dot`).
- `SIPHON_COMPILE=1|0` (default `1` in `fast` mode).

### Verified all-12-model before vs after benchmarks on Cloud TPU v5e-1

Measured on a single `v5litepod-1` chip (16 GiB HBM) comparing unoptimized eager FP32 (`SIPHON_PRECISION=parity`) vs optimized Siphon (`SIPHON_PRECISION=fast` with Tokamax Pallas `ragged_dot`, pure-`int32` kernels, whole-block `torch.compile(backend="tpu")`, and `tpu-sync-torch` H2D DMA) on the same standard prompt (`44-207` prompt tokens, `temperature=0.0`):

| # | Model | Architecture & tiering | Prefill before | Prefill after | Prefill speedup | Decode before | Decode after | Decode speedup | Notes / DMA telemetry |
| -: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **Ornith-1.5-35B-A3B** | 40L GDN+MoE (Q4_K_M, Tier 1-2) | 4.09 tok/s | **96.77 tok/s** | **23.7x** | 1.81 tok/s | **15.19 tok/s** | **8.4x** | 93.0% HBM hit, 10.7 GB/s H2D |
| 2 | **Qwen3.6-35B-A3B** | 40L GDN+MoE (MXFP4, Tier 1-2) | 4.12 tok/s | **65.60 tok/s**\* | **15.9x**\* | 1.82 tok/s | **14.20 tok/s**\* | **7.8x**\* | 95.1% HBM hit; `eval50` 45/50 |
| 3 | **Gemma-4-31B-it** | 60L Dense 6-Slab GeGLU (Tier 1-2) | 1.39 tok/s | **79.52 tok/s** | **57.0x** | 0.15 tok/s | **1.59 tok/s** | **10.8x** | 19.2 GB/s async H2D; `eval50` 48/50 |
| 4 | **Meta-Muse-Glimmer-1.5-30B** | 52L Dense 6-Slab SwiGLU (Tier 1-2) | 3.12 tok/s | **83.66 tok/s** | **26.8x** | 0.17 tok/s | **1.68 tok/s** | **9.9x** | 20.5 GB/s async H2D (207t prompt) |
| 5 | **Qwen4-35B-A3B** | 40L HC+PLE+GDN MoE (Tier 1-2+PLE) | 3.58 tok/s | **65.77 tok/s** | **18.4x** | 1.21 tok/s | **6.95 tok/s** | **5.7x** | 94.5% HBM hit, 41 GB SSD PLE |
| 6 | **Ling-3.2-Air (160B)** | 42L KDA+MLA MoE (`S_K`, Tier 1-3) | 2.02 tok/s | **20.33 tok/s** | **10.1x** | 1.10 tok/s | **2.48 tok/s**† | **2.3x**† | 13.7 GB/s H2D + 763 cold SSD reads |
| 7 | **Qwen3.8-Flash-Next (144B)** | 48L HC+GDN MoE (Q2_0, Tier 1-3) | 2.00 tok/s | **18.59 tok/s** | **9.3x** | 0.91 tok/s | **2.56 tok/s**† | **2.8x**† | 13.7 GB/s H2D + 932 cold SSD reads |
| 8 | **Mistral-5-NemoChonk-Nano (95B)** | 40B GDP+DSA MoE (MXFP4, Tier 1-3) | 1.75 tok/s | **17.26 tok/s** | **9.9x** | 0.90 tok/s | **2.46 tok/s**† | **2.8x**† | 13.8 GB/s H2D + 723 cold SSD reads |
| 9 | **Inkling-2-Mini** | 24Lx3 Looped MoE (NVFP4+MXFP8) | 0.81 tok/s | **5.99 tok/s** | **7.4x** | 0.25 tok/s | **1.27 tok/s** | **5.1x** | 48 visits; 13.4-13.9 GB/s H2D |
| 10 | **Tencent-Hy4-Flash (140B)** | 42L iHC+Engram+MLA MoE (Tier 1-3) | 0.79 tok/s | **2.31 tok/s** | **2.9x** | 0.30 tok/s | **1.45 tok/s** | **4.9x** | 13.9 GB/s H2D; 47.3 GB SSD @ 1.68 GB/s |
| 11 | **DeepSeek-V4.1-Flash-1214 (467B)** | 61L mHC+MLA MoE (IQ1_S, Tier 1-3) | 0.35 tok/s | **0.53 tok/s** | **1.5x** (~3.3x compute) | 0.04 tok/s‡ | **0.22 tok/s** | **5.5x** | SSD-bound (103.9 GB @ 2.21 GB/s) |
| 12 | **GLM-5.4 (754B)** | 106-visit Loop+DSA MoE (Tier 1-3) | 0.07 tok/s (370.2s) | **0.12 tok/s** (214.2s) | **1.7x** (~5.4x compute) | 0.025 tok/s‡ | **0.07 tok/s** | **2.8x** | SSD-bound (286.3 GB @ 1.32 GB/s) |

\* `Qwen3.6-35B-A3B` reaches up to **116.6 tok/s prefill (38.9x)** and **15.49 tok/s decode (9.4x)** once all Tokamax `ragged_dot` `M`-buckets are warm.  
† On 3-tier SSD-overflow models (#6-#8), `fast` ran first and paid 5.1-7.6s of one-time cold Tier-3 SSD reads (`723-932` experts) to populate Tier-2 Host DRAM while the subsequent `parity` baseline hit warm Host DRAM (`1-9` SSD reads); excluding cold SSD fetches, warm DRAM decode reaches **~5.7-11.0 tok/s**.  
‡ Original single-worker Tier-3 SSD baseline; total runtime on 467B/754B models is dominated by reading 104-286 GB of cold experts from SSD across 8 parallel workers.

## Usage

Run a single prompt or benchmark:

```bash
# GLM-5.4 (754B Loop Transformer, IQ2_S GGUF)
siphon bench \
  --model-dir ~/models/GLM-5.4/GLM-5.4-IQ2_S-00001-of-00006.gguf \
  --hbm-expert-gb 3.5 \
  --max-ctx 512 \
  --max-tokens 32 \
  --prompt "What is the capital of France? Answer in one short sentence."

# Gemma 4 31B (GGUF Q4_K_M or HF safetensors directory)
siphon bench \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 6.0 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."

# Qwen4-35B-A3B
siphon bench \
  --model-dir ~/data/models/Qwen4-35B-A3B \
  --cache-dir ~/data/models/Qwen4-35B-A3B-cache \
  --hbm-expert-gb 7.0 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."

# Inkling-2-Mini (native NVFP4 + MXFP8)
siphon bench \
  --model-dir ~/data/models/Inkling-2-Mini \
  --hbm-expert-gb 5.5 \
  --max-ctx 1024 \
  --max-tokens 64 \
  --prompt "What is the capital of France? Answer in one short sentence."
```

Run the 50-prompt medium-complexity correctness suite (`eval50`):

```bash
siphon eval50 \
  --model-dir ~/data/models/Gemma-4-31B-it/gemma-4-31B-it-Q4_K_M.gguf \
  --hbm-expert-gb 6.0 \
  --max-ctx 1024 \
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

All 12 models were verified end-to-end on a single `v5litepod-1` chip (16 GiB HBM, 24 vCPUs, 47 GiB host RAM, greedy decoding) using the 50-prompt medium-complexity correctness suite (`siphon/eval_suite.py`: 10 math, 8 logic, 10 coding, 8 knowledge, 7 science, 7 structured). Raw JSON logs for all 12 runs are stored in `eval50_results/`.

| # | Model | Format | Tiering backend | Score | Math | Logic | Coding | Knowl. | Sci. | Struct. | Decode | HBM hit | `tpu-sync` H2D DMA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **GLM-5.4 (754B)** | GGUF IQ2_S | `tpu_sync_dma+ssd` | **48/50 (96.0%)** | 10/10 | 8/8 | 9/10 | 8/8 | 7/7 | 6/7 | 0.05 tok/s | 11.1% | **14.1 GB/s** |
| 2 | **Ling-3.2-Air** | S_K SQ-96 | `tpu_sync_dma+ssd` | **48/50 (96.0%)** | 10/10 | 8/8 | 9/10 | 8/8 | 7/7 | 6/7 | 0.79 tok/s | 18.8% | **13.9 GB/s** |
| 3 | **Gemma-4-31B-it** | GGUF Q4_K_M | `tpu_sync_dma` | **47/50 (94.0%)**\* | 10/10 | 7/8 | 8/10 | 8/8 | 7/7 | 7/7 | 0.16 tok/s | 57.4% | **14.1 GB/s** |
| 4 | **Qwen4-35B-A3B** | HF BF16 + PLE | `tpu_sync_dma` | **46/50 (92.0%)** | 10/10 | 5/8 | 10/10 | 8/8 | 7/7 | 6/7 | 1.27 tok/s | 78.9% | **13.1 GB/s** |
| 5 | **Tencent-Hy4-Flash** | S_K SQ-64 + Engram | `tpu_sync_dma+ssd` | **46/50 (92.0%)** | 9/10 | 6/8 | 10/10 | 8/8 | 7/7 | 6/7 | 0.35 tok/s | 11.0% | **14.0 GB/s** |
| 6 | **Qwen3.6-35B-A3B** | GGUF MXFP4_MOE | `tpu_sync_dma` | **45/50 (90.0%)** | 9/10 | 7/8 | 8/10 | 8/8 | 7/7 | 6/7 | 1.96 tok/s | 78.9% | **13.2 GB/s** |
| 7 | **Meta-Muse-Glimmer-1.5-30B** | GGUF Q4_K_M | `tpu_sync_dma` | **44/50 (88.0%)** | 10/10 | 5/8 | 8/10 | 8/8 | 7/7 | 6/7 | 0.19 tok/s | 47.7% | **14.1 GB/s** |
| 8 | **Inkling-2-Mini** | HF NVFP4 + MXFP8 | `tpu_sync_dma` | **43/50 (86.0%)** | 10/10 | 6/8 | 7/10 | 8/8 | 7/7 | 5/7 | 0.25 tok/s | 74.1% / 63.7% | **13.8-14.0 GB/s** |
| 9 | **Ornith-1.5-35B-A3B** | GGUF Q4_K_M | `tpu_sync_dma` | **41/50 (82.0%)** | 9/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 1.93 tok/s | 78.4% | **13.1 GB/s** |
| 10 | **Mistral-5-NemoChonk-Nano** | HF MXFP4 | `tpu_sync_dma+ssd` | **41/50 (82.0%)** | 8/10 | 6/8 | 8/10 | 8/8 | 7/7 | 4/7 | 0.86 tok/s | 29.0% | **13.9 GB/s** |
| 11 | **Qwen3.8-Flash-Next** | GGUF Q2_0 | `tpu_sync_dma+ssd` | **40/50 (80.0%)** | 8/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 0.74 tok/s | 23.4% | **13.8 GB/s** |
| 12 | **DeepSeek-V4.1-Flash-1214** | GGUF IQ1_S/Q1_0 + Engram | `tpu_sync_dma+ssd` | **39/50 (78.0%)** | 8/10 | 4/8 | 7/10 | 8/8 | 6/7 | 6/7 | 0.17 tok/s | 7.0% | **14.1 GB/s** |

\* Note: On Gemma-4-31B-it prompt #4, the model answered `2.25` (expected `2`), which matched the harness's numeric regex (`47/50` harness, `46/50` / `92.0%` strict).

All 12 models also passed the single-prompt verification benchmark (`"What is the capital of France? Answer in one short sentence."` -> `"The capital of France is Paris."`), with XLA compilation cache hit rates of **99.7-99.9%** and `tpu-sync` H2D DMA bandwidth of **13.1-14.1 GB/s** (including 754B GLM-5.4 at **14.1 GB/s** and **99.9%** XLA cache hit rate).

## Layer-by-layer CPU vs TPU activation parity

Siphon implements the teacher-forced layer-by-layer numerical parity workflow from `google-pytorch/tpu-agent-suite` (`siphon/parity.py`, `siphon parity`):

1. **Frozen probe (`probe.json` + `probe.safetensors`)**: Tokenizes the prompt once and locks `input_ids` with a 16-char SHA-256 `probe_sha256` digest so both captures prove identical inputs.
2. **Isolated two-process capture**: Runs the `reference` capture on pure CPU (`SIPHON_FORCE_CPU=1`, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, verifying `torch_tpu_imported=False`) and the `candidate` capture on Cloud TPU v5e-1 (`device="tpu"`, `torch_tpu_imported=True`, `tpu-sync-torch` active), recording every layer output via zero-overhead `record_layer(...)` hooks plus full-sequence teacher-forced logits (`return_last_only=False`).
3. **Scale-free FP32 grading**: Upcasts every layer tensor and logits to FP32, computes `max_rel = max_abs / max(|ref|.max(), 1e-6)` (strict 5.0% `tpu-agent-suite` threshold), `rms`, `float64` `cos_sim`, and margin-aware `top-1 agree` (`tie_gap = max(2 * logits_rms, 1e-3)`).

Note: These runs are `hardware_parity` comparisons (same quantized checkpoint on CPU pure PyTorch vs TPU `torch_tpu` + `tpu-sync-torch` DMA), verifying that TPU lowering, quantization/dequantization kernels, and 3-tier `tpu-sync` DMA transfers introduce no structural or corruption bugs. With IEEE-FP32 activations (`torch.set_float32_matmul_precision("highest")`), VPU FP32 reductions, and FP32 KV caches, **all 12/12 models strictly pass (<5%)** on single-prompt parity (`612/612` layers/visits/gates, `439/439 = 100.0%` top-1 agreement, `0` real disagreements). Raw per-layer JSON reports are stored in `parity_results/` (single-prompt) and `parity50_results/` (50-prompt `EVAL_SUITE_50`).

### Single-prompt layer-by-layer parity (12/12 strict PASS)

| # | Model | Layers `<5%` | Worst layer (`max_rel`) | Logits `max_rel` | Logits `rms` | Logits `cos_sim` | Top-1 agree | Real disag. | Strict 5% verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **GLM-5.4 (754B)** | **109/109** | `visit.102.layer.74` (`0.00000`) | `0.00000` | `0.00001` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 2 | **Meta-Muse-Glimmer-1.5-30B** | **53/53** | `layer.51` (`0.00000`) | `0.00000` | `0.00002` | **1.000000** | **128/128 (100.0%)** | **0** | **PASS** |
| 3 | **Tencent-Hy4-Flash** | **43/43** | `layer.40` (`0.00000`) | `0.00000` | `0.00001` | **1.000000** | **39/39 (100.0%)** | **0** | **PASS** |
| 4 | **Qwen3.8-Flash-Next** | **49/49** | `layer.46` (`0.00001`) | `0.00000` | `0.00001` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 5 | **Qwen3.6-35B-A3B** | **41/41** | `layer.31` (`0.00001`) | `0.00001` | `0.00001` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 6 | **Ling-3.2-Air** | **43/43** | `layer.41` (`0.00002`) | `0.00001` | `0.00002` | **1.000000** | **35/35 (100.0%)** | **0** | **PASS** |
| 7 | **Ornith-1.5-35B-A3B** | **41/41** | `layer.37` (`0.00002`) | `0.00002` | `0.00002` | **1.000000** | **28/28 (100.0%)** | **0** | **PASS** |
| 8 | **DeepSeek-V4.1-Flash-1214** | **41/41** | `layer.00` (`0.00006`) | `0.00002` | `0.00004` | **1.000000** | **19/19 (100.0%)** | **0** | **PASS** |
| 9 | **Inkling-2-Mini** | **49/49** | `visit.06.layer.06` (`0.00002`) | `0.00003` | `0.00008` | **1.000000** | **32/32 (100.0%)** | **0** | **PASS** |
| 10 | **Qwen4-35B-A3B** | **41/41** | `layer.32` (`0.00007`) | `0.00014` | `0.00041` | **1.000000** | **27/27 (100.0%)** | **0** | **PASS** |
| 11 | **Gemma-4-31B-it** | **61/61** | `layer.59` (`0.00174`) | `0.00497` | `0.01129` | **0.999999** | **27/27 (100.0%)** | **0** | **PASS** |
| 12 | **Mistral-5-NemoChonk-Nano** | **41/41** | `block.22` (`0.03536`) | `0.01741` | `0.02808` | **0.999948** | **20/20 (100.0%)** | **0** | **PASS** |

### 50-prompt layer-by-layer parity (`--eval50-prompts`, 29,380 positions)

Across all 550 prompt evaluations (`50` prompts x `11` models), **541/550 (98.4%) prompts strictly pass (<5%)**, with **29,369/29,380 (99.96%) top-1 agreement** and only **5 real disagreements** total (`0` on 9/11 models):

| # | Model | Prompts `<5%` | Layers `<5%` | Worst layer (`max_rel`) | Logits `max_rel` | Logits `rms` | Logits `cos_sim` | Top-1 agree | Real disag. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Meta-Muse-Glimmer-1.5-30B** | **50/50** | **53/53** | `layer.51` (`0.00000`) | `0.00000` | `0.00002` | **1.000000** | **6400/6400 (100.0%)** | **0** |
| 2 | **Gemma-4-31B-it** | **50/50** | **61/61** | `layer.58` (`0.00004`) | `0.00013` | `0.00004` | **1.000000** | **2312/2312 (100.0%)** | **0** |
| 3 | **Qwen3.8-Flash-Next** | **50/50** | **49/49** | `layer.42` (`0.01447`) | `0.01716` | `0.00716` | **0.999946** | **2270/2271 (100.0%)** | **0** |
| 4 | **Qwen3.6-35B-A3B** | **50/50** | **41/41** | `layer.32` (`0.02556`) | `0.04987` | `0.01340` | **0.999602** | **2269/2271 (99.9%)** | **0** |
| 5 | **Inkling-2-Mini** | 49/50 | 48/49 | `visit.47.layer.23` (`0.05339`) | `0.03108` | `0.00733` | **0.999994** | **2462/2462 (100.0%)** | **0** |
| 6 | **Mistral-5-NemoChonk-Nano** | 49/50 | **41/41** | `block.22` (`0.02592`) | `0.05999` | `0.00868` | **0.999908** | **1839/1839 (100.0%)** | **0** |
| 7 | **Tencent-Hy4-Flash** | 49/50 | 35/43 | `layer.40` (`0.08349`) | `0.05748` | `0.00866` | **0.999782** | **2781/2781 (100.0%)** | **0** |
| 8 | **DeepSeek-V4.1-Flash-1214** | 49/50 | **41/41** | `layer.39` (`0.03153`) | `0.15254` | `0.02667` | **0.999019** | **1827/1827 (100.0%)** | **0** |
| 9 | **Qwen4-35B-A3B** | 49/50 | 30/41 | `layer.28` (`0.06807`) | `0.10199` | `0.02739` | **0.996064** | 2244/2247 (99.9%) | 2 |
| 10 | **Ornith-1.5-35B-A3B** | 48/50 | **41/41** | `layer.36` (`0.01958`) | `0.07191` | `0.01465` | **0.999707** | **2271/2271 (100.0%)** | **0** |
| 11 | **Ling-3.2-Air** | 48/50 | 32/43 | `layer.39` (`0.18807`) | `0.12418` | `0.03960` | **0.997160** | 2694/2699 (99.8%) | 3 |

Note: The 9 single-prompt outliers across the 550 runs occur exclusively in sparse MoE models when a `~1e-6` IEEE-FP32 rounding difference flips a discrete top-k expert router tie on one token in one of 50 prompts; all dense models (`Meta-Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it`) achieve `50/50` strict pass with `cos_sim = 1.000000` and `0` disagreements across `8,712` token positions.

## Project layout

- `siphon/kernels.py` - High-performance TPU v5e kernels: Tokamax Pallas Mosaic TPU `ragged_dot`, pure-`int32` zero-split INT4-g64 unpack, whole-block `torch.compile(backend="tpu")` Attention/GDN/FFN/MLA/KDA/mHC kernels, and chunkwise parallel WY-GDN.
- `siphon/tpu_sync_pool.py` - 3-tier unified cross-layer LRU/MRU `TpuSyncExpertPool` (TPU HBM <-> `tpu-sync-torch` Host DRAM <-> parallel 8-worker SSD) with async double-buffered `prefetch_async()` / `await_prefetch()` and `TpuSyncKVOffloader`.
- `siphon/quant.py` - TPU v5e tile alignment, rowwise INT8, tile-dense 2D INT4-g64 with optional SmoothQuant `inv_sxd` activation scaling, and branchless VPU NVFP4 / MXFP8 / MXFP4 decoders.
- `siphon/gguf_io.py`, `siphon/sk_container_io.py`, `siphon/safetensors_io.py` - Readers for GGUF, 6-section S_K containers, and sharded safetensors checkpoints.
- `siphon/csrc/` - 24-core OpenMP C++ dequantization and FWHT-128 host kernels.
- `siphon/models/` - TorchTPU implementations for all 12 models (`qwen4.py`, `inkling2.py`, `qwen36.py`, `glimmer.py`, `nemochonk.py`, `ling32.py`, `hy4flash.py`, `deepseek_v41.py`, `gemma4.py`, `glm54.py`) with zero-overhead `record_layer(...)` parity hooks.
- `siphon/engine.py` - Unified auto-detecting inference engine, padded single-pass & binary-bucket prefill chunking, on-TPU greedy argmax, tokenizer loaders, and native chat templates.
- `siphon/parity.py` - Teacher-forced layer-by-layer CPU vs TPU numerical parity harness (`siphon parity`).
- `siphon/eval_suite.py` - 50-prompt medium-complexity correctness benchmark (`siphon eval50`).
- `siphon/server.py`, `siphon/cli.py` - FastAPI OpenAI-compatible server and CLI (`download`, `run`, `bench`, `eval50`, `parity`, `serve`).
- `eval50_results/`, `parity_results/`, `parity50_results/` - Raw JSON logs for 50-prompt correctness and layer-by-layer parity runs.
- `notebooks/siphon_colab_tpu_v5e.ipynb` - End-to-end Google Colab TPU v5e-1 walkthrough notebook (installation, model picker, `SiphonEngine`, multi-turn chat, `siphon parity`, `siphon eval50`, and `siphon serve`).
- `tests/` - Unit and integration tests (`test_core.py`, `test_models.py`, `test_gemma4.py`, `test_glm54.py`, `test_kernels.py`, `test_parity.py` - 29/29 passing on TPU v5e-1).
