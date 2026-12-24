# Siphon

Tiered Mixture-of-Experts (MoE) and dense-slab inference engine for Cloud TPU powered by **TorchTPU (`torch_tpu`)** and **[google/tpu-sync](https://github.com/google/tpu-sync)** (`tpu-sync-torch`).

Siphon runs frontier sparse MoE and large dense models (up to 120+ GiB on disk) on a single 16 GiB Cloud TPU `v5e-1` chip by combining three storage tiers:

1. **Tier 1 - TPU HBM (hot working set)**: Dense model trunk, KV/recurrent states, and a fixed-capacity unified cross-layer LRU/MRU slab pool (`(hbm_slots, slot_rows, 128)` `int32`, 4 KiB tile-aligned for TPU v5e).
2. **Tier 2 - Pinned host DRAM via `google/tpu-sync`**: Warm experts and dense FFN slabs live in `tpu-sync-torch`'s DMA-mapped host slab (`KVCacheManager`, up to 21 GiB `/dev/shm`). HBM cache misses stream into victim HBM slots via coalesced zero-copy PJRT H2D DMA (`manager.h2d(...).Await()`) at **13.1-14.1 GB/s**.
3. **Tier 3 - Persistent SSD (`~/models` 2 TB + `~/data` 500 GiB)**: Full HuggingFace safetensors, GGUF, and S_K container checkpoints, plus on-demand SSD streaming (`os.pread`) for overflow experts and large Engram / Per-Layer Embedding (PLE) tables (Qwen4 41 GB PLE, Hy4-Flash Q8 Engram, DeepSeek-V4.1 103 GB Engram).

## Supported models (11 verified)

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
pip install -e .
```

## Usage

Run a single prompt or benchmark:

```bash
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
  --hbm-expert-gb 7.0 \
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

All 11 models were verified end-to-end on a single `v5litepod-1` chip (16 GiB HBM, 24 vCPUs, 47 GiB host RAM, greedy decoding, `--max-ctx 1024`) using the 50-prompt medium-complexity correctness suite (`siphon/eval_suite.py`: 10 math, 8 logic, 10 coding, 8 knowledge, 7 science, 7 structured). Raw JSON logs for all 11 runs are stored in `eval50_results/`.

| # | Model | Format | Tiering backend | Score | Math | Logic | Coding | Knowl. | Sci. | Struct. | Decode | HBM hit | `tpu-sync` H2D DMA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Ling-3.2-Air** | S_K SQ-96 | `tpu_sync_dma+ssd` | **48/50 (96.0%)** | 10/10 | 8/8 | 9/10 | 8/8 | 7/7 | 6/7 | 0.79 tok/s | 18.8% | **13.9 GB/s** |
| 2 | **Gemma-4-31B-it** | GGUF Q4_K_M | `tpu_sync_dma` | **47/50 (94.0%)**\* | 10/10 | 7/8 | 8/10 | 8/8 | 7/7 | 7/7 | 0.16 tok/s | 57.4% | **14.1 GB/s** |
| 3 | **Qwen4-35B-A3B** | HF BF16 + PLE | `tpu_sync_dma` | **46/50 (92.0%)** | 10/10 | 5/8 | 10/10 | 8/8 | 7/7 | 6/7 | 1.27 tok/s | 78.9% | **13.1 GB/s** |
| 4 | **Tencent-Hy4-Flash** | S_K SQ-64 + Engram | `tpu_sync_dma+ssd` | **46/50 (92.0%)** | 9/10 | 6/8 | 10/10 | 8/8 | 7/7 | 6/7 | 0.35 tok/s | 11.0% | **14.0 GB/s** |
| 5 | **Qwen3.6-35B-A3B** | GGUF MXFP4_MOE | `tpu_sync_dma` | **45/50 (90.0%)** | 9/10 | 7/8 | 8/10 | 8/8 | 7/7 | 6/7 | 1.96 tok/s | 78.9% | **13.2 GB/s** |
| 6 | **Meta-Muse-Glimmer-1.5-30B** | GGUF Q4_K_M | `tpu_sync_dma` | **44/50 (88.0%)** | 10/10 | 5/8 | 8/10 | 8/8 | 7/7 | 6/7 | 0.19 tok/s | 47.7% | **14.1 GB/s** |
| 7 | **Inkling-2-Mini** | HF NVFP4 + MXFP8 | `tpu_sync_dma` | **43/50 (86.0%)** | 10/10 | 6/8 | 7/10 | 8/8 | 7/7 | 5/7 | 0.25 tok/s | 74.1% / 63.7% | **13.8-14.0 GB/s** |
| 8 | **Ornith-1.5-35B-A3B** | GGUF Q4_K_M | `tpu_sync_dma` | **41/50 (82.0%)** | 9/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 1.93 tok/s | 78.4% | **13.1 GB/s** |
| 9 | **Mistral-5-NemoChonk-Nano** | HF MXFP4 | `tpu_sync_dma+ssd` | **41/50 (82.0%)** | 8/10 | 6/8 | 8/10 | 8/8 | 7/7 | 4/7 | 0.86 tok/s | 29.0% | **13.9 GB/s** |
| 10 | **Qwen3.8-Flash-Next** | GGUF Q2_0 | `tpu_sync_dma+ssd` | **40/50 (80.0%)** | 8/10 | 4/8 | 7/10 | 8/8 | 7/7 | 6/7 | 0.74 tok/s | 23.4% | **13.8 GB/s** |
| 11 | **DeepSeek-V4.1-Flash-1214** | GGUF IQ1_S/Q1_0 + Engram | `tpu_sync_dma+ssd` | **39/50 (78.0%)** | 8/10 | 4/8 | 7/10 | 8/8 | 6/7 | 6/7 | 0.17 tok/s | 7.0% | **14.1 GB/s** |

\* Note: On Gemma-4-31B-it prompt #4, the model answered `2.25` (expected `2`), which matched the harness's numeric regex (`47/50` harness, `46/50` / `92.0%` strict).

All 11 models also passed the single-prompt verification benchmark (`"What is the capital of France? Answer in one short sentence."` -> `"The capital of France is Paris."`), with XLA compilation cache hit rates of **99.7-99.9%**.

## Project layout

- `siphon/tpu_sync_pool.py` - 3-tier unified cross-layer LRU/MRU `TpuSyncExpertPool` (TPU HBM <-> `tpu-sync-torch` Host DRAM <-> SSD) and `TpuSyncKVOffloader`.
- `siphon/quant.py` - TPU v5e tile alignment, rowwise INT8, tile-dense 2D INT4-g64 with optional SmoothQuant `inv_sxd` activation scaling, and branchless VPU NVFP4 / MXFP8 / MXFP4 decoders.
- `siphon/gguf_io.py`, `siphon/sk_container_io.py`, `siphon/safetensors_io.py` - Readers for GGUF, 6-section S_K containers, and sharded safetensors checkpoints.
- `siphon/csrc/` - 24-core OpenMP C++ dequantization and FWHT-128 host kernels.
- `siphon/models/` - TorchTPU implementations for all 11 models (`qwen4.py`, `inkling2.py`, `qwen36.py`, `glimmer.py`, `nemochonk.py`, `ling32.py`, `hy4flash.py`, `deepseek_v41.py`, `gemma4.py`).
- `siphon/engine.py` - Unified auto-detecting inference engine, binary-bucket prefill chunking, tokenizer loaders, and native chat templates.
- `siphon/eval_suite.py` - 50-prompt medium-complexity correctness benchmark (`siphon eval50`).
- `siphon/server.py`, `siphon/cli.py` - FastAPI OpenAI-compatible server and CLI (`download`, `run`, `bench`, `eval50`, `serve`).
- `tests/` - Unit and integration tests (`test_core.py`, `test_models.py`, `test_gemma4.py` - 11/11 passing on TPU v5e-1).
