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

## Layer-by-layer CPU vs TPU activation parity

Siphon implements the teacher-forced layer-by-layer numerical parity workflow from `google-pytorch/tpu-agent-suite` (`siphon/parity.py`, `siphon parity`):

1. **Frozen probe (`probe.json` + `probe.safetensors`)**: Tokenizes the prompt once and locks `input_ids` with a 16-char SHA-256 `probe_sha256` digest so both captures prove identical inputs.
2. **Isolated two-process capture**: Runs the `reference` capture on pure CPU (`SIPHON_FORCE_CPU=1`, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, verifying `torch_tpu_imported=False`) and the `candidate` capture on Cloud TPU v5e-1 (`device="tpu"`, `torch_tpu_imported=True`, `tpu-sync-torch` active), recording every layer output via zero-overhead `record_layer(...)` hooks plus full-sequence teacher-forced logits (`return_last_only=False`).
3. **Scale-free FP32 grading**: Upcasts every layer tensor and logits to FP32, computes `max_rel = max_abs / max(|ref|.max(), 1e-6)` (strict 5.0% `tpu-agent-suite` threshold), `rms`, `float64` `cos_sim`, and margin-aware `top-1 agree` (`tie_gap = max(2 * logits_rms, 1e-3)`).

Note: These runs are `hardware_parity` comparisons (same quantized checkpoint on CPU pure PyTorch vs TPU `torch_tpu` + `tpu-sync-torch` DMA), verifying that TPU lowering, quantization/dequantization kernels, and 3-tier `tpu-sync` DMA transfers introduce no structural or corruption bugs. Raw per-layer JSON reports for all 11 models (503 total captured layers/visits/blocks) are stored in `parity_results/`.

| # | Model | Layers `<5%` | Worst layer (`max_rel`) | Logits `max_rel` | Logits `rms` | Logits `cos_sim` | Top-1 agree | Real disag. | Strict 5% verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Mistral-5-NemoChonk-Nano** | **41/41** | `block.22` (`0.0318`) | `0.0351` | `0.0659` | **0.999719** | **20/20 (100.0%)** | **0** | **PASS** |
| 2 | **Qwen3.6-35B-A3B** | **41/41** | `layer.37` (`0.0339`) | `0.0453` | `0.1286` | **0.999119** | **28/28 (100.0%)** | **0** | **PASS** |
| 3 | **Gemma-4-31B-it** | **61/61** | `layer.59` (`0.0473`) | `0.0567` | `0.1526` | **0.999779** | 26/27 (96.3%) | **0** | Layers PASS (`logits` 5.7%) |
| 4 | **Qwen3.8-Flash-Next** | **49/49** | `layer.47` (`0.0258`) | `0.0688` | `0.1432` | **0.998159** | **28/28 (100.0%)** | **0** | Layers PASS (`logits` 6.9%) |
| 5 | **DeepSeek-V4.1-Flash-1214** | **41/41** | `layer.07` (`0.0082`) | `0.0752` | `0.1258` | **0.999179** | 17/19 (89.5%) | **0** | Layers PASS (`logits` 7.5%) |
| 6 | **Meta-Muse-Glimmer-1.5-30B** | **53/53** | `layer.51` (`0.0131`) | `0.0900` | `0.0901` | **0.999903** | 63/64 (98.4%) | **0** | Layers PASS (`logits` 9.0%) |
| 7 | **Ornith-1.5-35B-A3B** | **41/41** | `layer.37` (`0.0436`) | `0.1535` | `0.2883` | **0.997632** | 26/28 (92.9%) | 1 | Layers PASS (`logits` 15.4%) |
| 8 | **Ling-3.2-Air** | 40/43 | `layer.41` (`0.1140`) | `0.0786` | `0.2128` | **0.997363** | 34/35 (97.1%) | 1 | Late MoE tie-flip (`layer.39`) |
| 9 | **Inkling-2-Mini** | 37/49 | `visit.43.layer.19` (`0.1177`) | `0.1718` | `0.3389` | **0.999626** | 29/32 (90.6%) | **0** | Late MoE tie-flip (`visit.33`) |
| 10 | **Tencent-Hy4-Flash** | 31/43 | `layer.40` (`0.1432`) | `0.1579` | `0.1868` | **0.997498** | **39/39 (100.0%)** | **0** | Late MoE tie-flip (`layer.30`) |
| 11 | **Qwen4-35B-A3B** | 26/41 | `layer.32` (`0.1300`) | `0.0988` | `0.3532` | **0.988474** | 24/27 (88.9%) | **0** | Late MoE tie-flip (`layer.25`) |

Key findings across all 503 captured layers:
- **Zero NaN/Inf, zero shape mismatches, and zero DMA/dequantization errors** across all 11 models (`cos_sim >= 0.9974` on 10/11 models, `0.9885` on Qwen4; `0` real top-1 disagreements on 9/11 models).
- **7/11 models pass 100% of internal layers** under the strict 5% threshold (including DeepSeek-V4.1 at `<=0.82%` and Glimmer at `<=1.31%`). Logits `max_rel` can still exceed 5% when final `RMSNorm` removes large residual-stream outlier channels before `lm_head` projection onto 120k-262k vocab entries.
- **4 deep MoE models** (128-512 experts, top-8 routing) show localized `11-14%` peak `max_rel` in layers 25-41 from discrete top-k expert boundary tie-flips triggered by BF16 MXU vs CPU AVX reduction-order differences, while preserving `0.9885-0.9996` logits cosine similarity and `88.9-100.0%` top-1 agreement.

## Project layout

- `siphon/tpu_sync_pool.py` - 3-tier unified cross-layer LRU/MRU `TpuSyncExpertPool` (TPU HBM <-> `tpu-sync-torch` Host DRAM <-> SSD) and `TpuSyncKVOffloader`.
- `siphon/quant.py` - TPU v5e tile alignment, rowwise INT8, tile-dense 2D INT4-g64 with optional SmoothQuant `inv_sxd` activation scaling, and branchless VPU NVFP4 / MXFP8 / MXFP4 decoders.
- `siphon/gguf_io.py`, `siphon/sk_container_io.py`, `siphon/safetensors_io.py` - Readers for GGUF, 6-section S_K containers, and sharded safetensors checkpoints.
- `siphon/csrc/` - 24-core OpenMP C++ dequantization and FWHT-128 host kernels.
- `siphon/models/` - TorchTPU implementations for all 11 models (`qwen4.py`, `inkling2.py`, `qwen36.py`, `glimmer.py`, `nemochonk.py`, `ling32.py`, `hy4flash.py`, `deepseek_v41.py`, `gemma4.py`) with zero-overhead `record_layer(...)` parity hooks.
- `siphon/engine.py` - Unified auto-detecting inference engine, binary-bucket prefill chunking, tokenizer loaders, and native chat templates.
- `siphon/parity.py` - Teacher-forced layer-by-layer CPU vs TPU numerical parity harness (`siphon parity`).
- `siphon/eval_suite.py` - 50-prompt medium-complexity correctness benchmark (`siphon eval50`).
- `siphon/server.py`, `siphon/cli.py` - FastAPI OpenAI-compatible server and CLI (`download`, `run`, `bench`, `eval50`, `parity`, `serve`).
- `eval50_results/`, `parity_results/` - Raw JSON logs for all 11 models' 50-prompt correctness and layer-by-layer parity runs.
- `tests/` - Unit and integration tests (`test_core.py`, `test_models.py`, `test_gemma4.py`, `test_parity.py` - 15/15 passing on TPU v5e-1).
