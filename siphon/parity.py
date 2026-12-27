"""Layer-by-layer activation numerical parity harness for Siphon.

Implements the teacher-forced numerical parity methodology from
google-pytorch/tpu-agent-suite (`numerical-parity`):
  1. Freeze tokenized probe inputs once (`probe.json` + `probe.safetensors`) with
     a cryptographic `probe_sha256` digest so reference and candidate runs prove
     identical token inputs.
  2. Capture every layer's output activation and full-sequence teacher-forced
     logits (`return_last_only=False`) in two isolated processes:
       - `reference`: CPU pure PyTorch (`SIPHON_FORCE_CPU=1`, `torch_tpu` not
         imported, `use_tpu_sync=False`).
       - `candidate`: Cloud TPU (`torch_tpu` imported, `device="tpu"`,
         `tpu-sync-torch` active, synchronized before host transfer).
  3. Compare every tensor in FP32 using scale-free relative error
     (`max_rel = max_abs / max(|ref|.max(), 1e-6)`), `max_abs`, `rms`, `mse`,
     `cos_sim`, and margin-aware `top-1 agree` on logits
     (`tie_gap = max(2.0 * logits_rms, 1e-3)`), localizing the earliest failing
     layer if any layer exceeds tolerance (default `rel_tolerance = 0.05`).
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
import torch

from siphon.tpu_sync_pool import sync_device


SCHEMA_VERSION = 1
DEFAULT_PROMPTS: List[str] = [
    "Explain how Mixture-of-Experts routing works in two concise sentences.",
]
DEFAULT_REL_TOLERANCE = 0.05


# ---------------------------------------------------------------------------
# Zero-overhead layer activation capture hook
# ---------------------------------------------------------------------------

_ACTIVE_CAPTURE: Optional["LayerCaptureContext"] = None


class LayerCaptureContext:
    """Context manager that records layer activations during a forward pass.

    During forward execution, tensors are only `.detach()`-referenced (no mid-pass
    TPU sync barriers, preserving the exact production XLA graph). Calling
    `materialize()` after `forward()` performs a single `sync_device()` and
    transfers all captured tensors to contiguous CPU tensors.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._raw: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._prev: Optional[LayerCaptureContext] = None

    def record(self, name: str, tensor: torch.Tensor) -> None:
        self._raw[name] = tensor.detach()

    def materialize(self) -> OrderedDict[str, torch.Tensor]:
        sync_device(self.device)
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for name, t in self._raw.items():
            out[name] = t.to("cpu").contiguous()
        self._raw.clear()
        return out

    def __enter__(self) -> "LayerCaptureContext":
        global _ACTIVE_CAPTURE
        self._prev = _ACTIVE_CAPTURE
        _ACTIVE_CAPTURE = self
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        global _ACTIVE_CAPTURE
        _ACTIVE_CAPTURE = self._prev
        self._prev = None


def record_layer(name: str, tensor: torch.Tensor) -> None:
    """Record a layer output tensor when parity capture is active (no-op otherwise)."""
    cap = _ACTIVE_CAPTURE
    if cap is not None:
        cap.record(name, tensor)


# ---------------------------------------------------------------------------
# Frozen teacher-forced probe (probe.json + probe.safetensors)
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def probe_digest(manifest_without_hash: Dict[str, Any], safetensors_path: Path) -> str:
    """16-hex-char SHA-256 digest covering probe metadata and exact input_ids bytes."""
    h = hashlib.sha256()
    clean = {k: v for k, v in manifest_without_hash.items() if k != "probe_sha256"}
    h.update(_canonical_json_bytes(clean))
    h.update(b"\n")
    h.update(safetensors_path.read_bytes())
    return h.hexdigest()[:16]


def _load_tokenizer_and_type_lightweight(model_dir: Path) -> Tuple[Any, str]:
    """Load only the tokenizer and model_type without loading checkpoint weights."""
    from siphon.engine import load_tokenizer
    from siphon.gguf_io import GgufModelReader, build_tokenizer_from_gguf

    is_gguf = (model_dir.is_file() and model_dir.suffix == ".gguf") or (
        model_dir.is_dir()
        and not bool(list(model_dir.glob("*.safetensors")))
        and bool(list(model_dir.glob("*.gguf")))
    )
    if is_gguf:
        with GgufModelReader(model_dir, load_tokenizer_meta=True) as g_probe:
            arch = g_probe.arch
            tok_dir = model_dir.parent if model_dir.is_file() else model_dir
            if (tok_dir / "tokenizer.json").exists():
                tok = load_tokenizer(tok_dir)
            else:
                tok = build_tokenizer_from_gguf(g_probe)
        if arch in ("glimmer", "muse-glimmer", "muse_glimmer"):
            arch = "glimmer"
        elif arch in ("gemma4", "gemma4_text"):
            arch = "gemma4"
        return tok, arch

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model_type = raw_cfg.get("model_type", "")
    else:
        raise FileNotFoundError(f"Cannot detect model type from {model_dir}")

    tok = load_tokenizer(model_dir)
    return tok, model_type


def write_probe(
    probe_dir: Path | str,
    *,
    model_id: str,
    model_type: str,
    prompts_tokens: Sequence[Tuple[str, str, Sequence[int]]],
) -> Dict[str, Any]:
    """Write frozen `probe.json` and `probe.safetensors` from pre-tokenized prompts."""
    pdir = Path(probe_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    prompt_entries: List[Dict[str, Any]] = []
    for idx, (raw_text, formatted_text, ids) in enumerate(prompts_tokens):
        pid = f"p{idx}"
        t_ids = torch.tensor(list(ids), dtype=torch.int64)
        if t_ids.ndim != 1 or t_ids.numel() == 0:
            raise ValueError(f"Probe prompt {pid} produced empty or non-1D token ids")
        tensors[f"{pid}/input_ids"] = t_ids
        prompt_entries.append(
            {
                "id": pid,
                "text": raw_text,
                "formatted": formatted_text,
                "num_tokens": int(t_ids.numel()),
            }
        )

    st_path = pdir / "probe.safetensors"
    st_save_file(tensors, str(st_path))
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "model_type": model_type,
        "prompts": prompt_entries,
    }
    manifest["probe_sha256"] = probe_digest(manifest, st_path)
    (pdir / "probe.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_probe_from_model_dir(
    model_dir: Path | str,
    probe_dir: Path | str,
    *,
    model_id: Optional[str] = None,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    use_chat_template: bool = True,
    max_probe_tokens: int = 64,
) -> Dict[str, Any]:
    """Tokenize prompts using the model's native tokenizer and freeze them to disk."""
    from siphon.engine import format_chat_prompt

    mdir = Path(model_dir).expanduser()
    tok, model_type = _load_tokenizer_and_type_lightweight(mdir)
    label = model_id or (mdir.parent.name if mdir.is_file() else mdir.name)
    encoded: List[Tuple[str, str, List[int]]] = []
    for raw in prompts:
        if use_chat_template:
            formatted = format_chat_prompt(model_type, [{"role": "user", "content": raw}])
        else:
            formatted = raw
        try:
            enc = tok.encode(formatted, add_special_tokens=False)
        except TypeError:
            enc = tok.encode(formatted)
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        if max_probe_tokens > 0 and len(ids) > max_probe_tokens:
            ids = ids[:max_probe_tokens]
        encoded.append((raw, formatted, ids))
    return write_probe(probe_dir, model_id=label, model_type=model_type, prompts_tokens=encoded)


def load_probe(probe_dir: Path | str) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load frozen probe and verify its SHA-256 integrity digest."""
    pdir = Path(probe_dir)
    manifest = json.loads((pdir / "probe.json").read_text(encoding="utf-8"))
    st_path = pdir / "probe.safetensors"
    actual = probe_digest(manifest, st_path)
    expected = manifest.get("probe_sha256")
    if actual != expected:
        raise ValueError(f"Probe integrity mismatch in {pdir}: expected {expected}, got {actual}")
    tensors = st_load_file(str(st_path))
    return manifest, tensors


# ---------------------------------------------------------------------------
# Teacher-forced capture (reference CPU or candidate TPU)
# ---------------------------------------------------------------------------


def capture_engine(
    engine: Any,
    probe_dir: Path | str,
    out_prefix: Path | str,
    *,
    role: str,
    model_id: Optional[str] = None,
    independent_reference: bool = False,
    allow_cpu_candidate: bool = False,
) -> Dict[str, Any]:
    """Run teacher-forced layer-by-layer capture on an initialized SiphonEngine."""
    if role not in ("reference", "candidate"):
        raise ValueError(f"role must be 'reference' or 'candidate', got {role!r}")

    probe_manifest, probe_tensors = load_probe(probe_dir)
    dev = engine.device
    torch_tpu_imported = "torch_tpu" in sys.modules

    if role == "reference" and dev.type != "cpu":
        raise ValueError(f"reference capture must run on CPU, got device={dev}")
    if role == "candidate" and not allow_cpu_candidate:
        if dev.type != "tpu":
            raise ValueError(f"candidate capture must run on TPU, got device={dev}")
        if not torch_tpu_imported:
            raise ValueError("candidate capture requires torch_tpu to be imported")

    t0 = time.perf_counter()
    prompts_list = probe_manifest["prompts"]
    per_prompt_storage = len(prompts_list) > 1
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prompts_dir = Path(f"{prefix}_prompts")
    if per_prompt_storage:
        prompts_dir.mkdir(parents=True, exist_ok=True)

    saved_tensors: Dict[str, torch.Tensor] = {}
    prompt_summaries: List[Dict[str, Any]] = []
    expected_layers: Optional[List[str]] = None
    n_prompts = len(prompts_list)
    pad_buckets = (32, 48, 64, 80, 96, 128, 192, 256)

    with torch.no_grad():
        for idx_p, p_info in enumerate(prompts_list):
            pid = p_info["id"]
            ids_t = probe_tensors[f"{pid}/input_ids"]
            ids_np = ids_t.to(torch.int64).cpu().numpy()
            orig_t = int(ids_np.shape[0])
            run_ids = ids_np.tolist()
            # Causal right-padding to static buckets prevents per-prompt XLA recompilation
            # on multi-prompt runs; outputs are sliced back to [:orig_t] identically on CPU & TPU.
            if per_prompt_storage:
                pad_len = next((b for b in pad_buckets if b >= orig_t), orig_t)
                if pad_len > orig_t:
                    run_ids = run_ids + [0] * (pad_len - orig_t)
            max_ctx = max(int(engine.max_ctx), len(run_ids) + 16)
            cache = engine.model.create_cache(max_ctx=max_ctx)

            with LayerCaptureContext(dev) as cap:
                logits = engine.model.forward(run_ids, cache, return_last_only=False)
                layers_cpu = cap.materialize()
            logits_cpu = logits.detach().to("cpu").contiguous()
            if logits_cpu.ndim == 3 and logits_cpu.shape[0] == 1:
                logits_cpu = logits_cpu[0]
            if logits_cpu.shape[0] > orig_t:
                logits_cpu = logits_cpu[:orig_t].contiguous()

            layer_names = list(layers_cpu.keys())
            if expected_layers is None:
                expected_layers = layer_names
            elif layer_names != expected_layers:
                raise RuntimeError(
                    f"Inconsistent layer capture list across prompts: "
                    f"{len(layer_names)} vs {len(expected_layers)}"
                )

            p_tensors: Dict[str, torch.Tensor] = {f"{pid}/logits": logits_cpu}
            for lname, ltensor in layers_cpu.items():
                out_t = ltensor[:orig_t].contiguous() if ltensor.shape[0] > orig_t else ltensor
                p_tensors[f"{pid}/module/{lname}"] = out_t

            if per_prompt_storage:
                st_save_file(p_tensors, str(prompts_dir / f"{pid}.safetensors"))
                del p_tensors, logits_cpu, layers_cpu, logits, cache
                if (idx_p + 1) % 10 == 0 or (idx_p + 1) == n_prompts:
                    print(
                        f"[parity]   {role} ({dev.type}): captured {idx_p + 1}/{n_prompts} prompts "
                        f"({time.perf_counter() - t0:.1f}s elapsed)",
                        flush=True,
                    )
            else:
                saved_tensors.update(p_tensors)

            prompt_summaries.append(
                {
                    "id": pid,
                    "num_tokens": orig_t,
                    "logits_shape": list(saved_tensors[f"{pid}/logits"].shape) if not per_prompt_storage else [orig_t],
                    "layers_captured": len(layer_names),
                }
            )

    wall_s = time.perf_counter() - t0
    st_out = Path(f"{prefix}.safetensors")
    json_out = Path(f"{prefix}.json")
    if not per_prompt_storage:
        st_save_file(saved_tensors, str(st_out))

    backend_name = (
        engine.model.expert_pool.backend_name
        if hasattr(engine.model, "expert_pool") and engine.model.expert_pool is not None
        else ("tpu_only" if dev.type == "tpu" else "cpu")
    )
    tpu_sync_active = bool(
        hasattr(engine.model, "expert_pool")
        and engine.model.expert_pool is not None
        and getattr(engine.model.expert_pool, "use_tpu_sync", False)
    )
    telemetry_summary = (
        engine.model.expert_pool.telemetry.summary()
        if hasattr(engine.model, "expert_pool") and engine.model.expert_pool is not None
        else ""
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "role": role,
        "model_id": model_id or probe_manifest["model_id"],
        "model_type": getattr(engine, "model_type", probe_manifest.get("model_type", "")),
        "device": dev.type,
        "backend": backend_name,
        "probe_sha256": probe_manifest["probe_sha256"],
        "storage": "per_prompt" if per_prompt_storage else "single_file",
        "layers": expected_layers or [],
        "independent_reference": bool(independent_reference),
        "comparison_mode": "independent_reference" if independent_reference else "hardware_parity",
        "evidence": {
            "torch_version": torch.__version__,
            "torch_tpu_imported": torch_tpu_imported,
            "tpu_sync_active": tpu_sync_active,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "capture_wall_s": round(wall_s, 3),
            "telemetry": telemetry_summary,
        },
        "prompts": prompt_summaries,
    }
    json_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def capture_from_model_dir(
    model_dir: Path | str,
    probe_dir: Path | str,
    out_prefix: Path | str,
    *,
    role: str,
    model_id: Optional[str] = None,
    hbm_expert_gb: float = 6.0,
    max_ctx: int = 256,
    cache_dir: Optional[str | Path] = None,
    enable_shm: bool = False,
    allow_cpu_candidate: bool = False,
    tpu_fp32_precision: Optional[str] = None,
) -> Dict[str, Any]:
    """Instantiate SiphonEngine for `role` and write `{out_prefix}.{json,safetensors}`."""
    from siphon.engine import SiphonEngine

    if role == "reference":
        dev = torch.device("cpu")
        use_tpu_sync = False
    elif role == "candidate":
        dev = torch.device("cpu") if allow_cpu_candidate else torch.device("tpu")
        use_tpu_sync = not allow_cpu_candidate
        if dev.type == "tpu":
            if tpu_fp32_precision:
                torch.set_float32_matmul_precision(tpu_fp32_precision)
            else:
                from siphon.kernels import configure_tpu_precision

                configure_tpu_precision(True)
    else:
        raise ValueError(f"Unknown role: {role!r}")

    engine = SiphonEngine(
        model_dir,
        hbm_expert_gb=hbm_expert_gb,
        max_ctx=max_ctx,
        cache_dir=cache_dir,
        use_tpu_sync=use_tpu_sync,
        enable_shm=enable_shm,
        device=dev,
    )
    try:
        return capture_engine(
            engine,
            probe_dir,
            out_prefix,
            role=role,
            model_id=model_id,
            independent_reference=False,
            allow_cpu_candidate=allow_cpu_candidate,
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Comparison & grading (matching google-pytorch/tpu-agent-suite)
# ---------------------------------------------------------------------------


def _as_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32)


def tensor_diff(ref: torch.Tensor, cand: torch.Tensor) -> Dict[str, Any]:
    """Compute exact tpu-agent-suite diff metrics plus cosine similarity."""
    if tuple(ref.shape) != tuple(cand.shape):
        return {
            "shape_mismatch": True,
            "ref_shape": list(ref.shape),
            "cand_shape": list(cand.shape),
            "has_nonfinite": True,
            "max_abs": float("inf"),
            "reference_scale": 0.0,
            "max_rel": float("inf"),
            "mse": float("inf"),
            "rms": float("inf"),
            "cos_sim": 0.0,
        }

    r = _as_f32(ref)
    c = _as_f32(cand)
    r_nonfinite = bool((~torch.isfinite(r)).any().item())
    c_nonfinite = bool((~torch.isfinite(c)).any().item())
    if r_nonfinite or c_nonfinite:
        return {
            "shape_mismatch": False,
            "shape": list(r.shape),
            "has_nonfinite": True,
            "ref_nonfinite": r_nonfinite,
            "cand_nonfinite": c_nonfinite,
            "max_abs": float("inf"),
            "reference_scale": 0.0,
            "max_rel": float("inf"),
            "mse": float("inf"),
            "rms": float("inf"),
            "cos_sim": 0.0,
        }

    diff = (r - c).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    ref_max = float(r.abs().max().item()) if r.numel() > 0 else 0.0
    ref_scale = max(ref_max, 1e-6)
    max_rel = max_abs / ref_scale
    mse = float(((r - c) ** 2).mean().item()) if diff.numel() > 0 else 0.0
    rms = math.sqrt(mse)

    r_flat = r.reshape(-1).to(torch.float64)
    c_flat = c.reshape(-1).to(torch.float64)
    r_norm = float(torch.linalg.vector_norm(r_flat).item())
    c_norm = float(torch.linalg.vector_norm(c_flat).item())
    if r_norm == 0.0 and c_norm == 0.0:
        cos_sim = 1.0
    elif r_norm == 0.0 or c_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = max(-1.0, min(1.0, float(torch.dot(r_flat, c_flat).item() / (r_norm * c_norm))))

    return {
        "shape_mismatch": False,
        "shape": list(r.shape),
        "has_nonfinite": False,
        "max_abs": max_abs,
        "reference_scale": ref_scale,
        "max_rel": max_rel,
        "mse": mse,
        "rms": rms,
        "cos_sim": cos_sim,
    }


def top1_agreement(ref_logits: torch.Tensor, cand_logits: torch.Tensor, rms: float) -> Dict[str, Any]:
    """Margin-aware top-1 agreement on teacher-forced logits (tpu-agent-suite formula).

    A top-1 flip where `ref_top1 - ref_top2 <= tie_gap` (`tie_gap = max(2*rms, 1e-3)`)
    is explained by bf16 rounding noise; larger margins are flagged as real disagreements.
    """
    r = _as_f32(ref_logits)
    c = _as_f32(cand_logits)
    if r.ndim == 3:
        r = r.reshape(-1, r.shape[-1])
        c = c.reshape(-1, c.shape[-1])
    elif r.ndim == 1:
        r = r.unsqueeze(0)
        c = c.unsqueeze(0)

    T = int(r.shape[0])
    V = int(r.shape[-1])
    tie_gap = max(2.0 * float(rms), 1e-3)

    ref_top2_vals, ref_top2_idx = torch.topk(r, k=min(2, V), dim=-1)
    cand_top1_idx = torch.argmax(c, dim=-1)

    agree = 0
    explained_by_rounding = 0
    real_disagreements: List[Dict[str, Any]] = []
    rounding_flips: List[Dict[str, Any]] = []

    for pos in range(T):
        r_id = int(ref_top2_idx[pos, 0].item())
        c_id = int(cand_top1_idx[pos].item())
        if r_id == c_id:
            agree += 1
            continue
        if V >= 2:
            margin = float((ref_top2_vals[pos, 0] - ref_top2_vals[pos, 1]).item())
        else:
            margin = float("inf")
        detail = {
            "pos": pos,
            "ref_id": r_id,
            "cand_id": c_id,
            "ref_margin": round(margin, 6),
            "tie_gap": round(tie_gap, 6),
        }
        if margin <= tie_gap:
            explained_by_rounding += 1
            rounding_flips.append(detail)
        else:
            real_disagreements.append(detail)

    return {
        "positions": T,
        "agree": agree,
        "agree_rate": (agree / T) if T > 0 else 1.0,
        "tie_gap": tie_gap,
        "explained_by_rounding": explained_by_rounding,
        "real_disagreements": len(real_disagreements),
        "real_disagreement_details": real_disagreements,
        "rounding_flip_details": rounding_flips,
    }


def tolerance_breaches(
    entry: Dict[str, Any],
    *,
    rel_tol: float = DEFAULT_REL_TOLERANCE,
    abs_tol: Optional[float] = None,
) -> List[str]:
    breaches: List[str] = []
    if entry.get("shape_mismatch"):
        breaches.append(f"shape mismatch {entry.get('ref_shape')} vs {entry.get('cand_shape')}")
    if entry.get("has_nonfinite"):
        breaches.append("non-finite values (NaN/Inf)")
    if entry.get("max_rel", 0.0) > rel_tol:
        breaches.append(f"max_rel={entry['max_rel']:.4f} > {rel_tol:.4f}")
    if abs_tol is not None and entry.get("max_abs", 0.0) > abs_tol:
        breaches.append(f"max_abs={entry['max_abs']:.4f} > {abs_tol:.4f}")
    return breaches


def check_comparable(
    ref_manifest: Dict[str, Any],
    cand_manifest: Dict[str, Any],
    *,
    allow_cpu_candidate: bool = False,
) -> List[str]:
    """Verify strict comparability preconditions from tpu-agent-suite."""
    errors: List[str] = []
    if ref_manifest.get("role") != "reference":
        errors.append(f"reference manifest has role={ref_manifest.get('role')!r}")
    if cand_manifest.get("role") != "candidate":
        errors.append(f"candidate manifest has role={cand_manifest.get('role')!r}")
    if not allow_cpu_candidate:
        if cand_manifest.get("device") != "tpu":
            errors.append(f"candidate device must be 'tpu', got {cand_manifest.get('device')!r}")
        if not cand_manifest.get("evidence", {}).get("torch_tpu_imported", False):
            errors.append("candidate evidence.torch_tpu_imported is False")
    if ref_manifest.get("probe_sha256") != cand_manifest.get("probe_sha256"):
        errors.append(
            f"probe_sha256 mismatch: ref={ref_manifest.get('probe_sha256')} "
            f"vs cand={cand_manifest.get('probe_sha256')}"
        )
    if ref_manifest.get("model_id") != cand_manifest.get("model_id"):
        errors.append(
            f"model_id mismatch: ref={ref_manifest.get('model_id')} "
            f"vs cand={cand_manifest.get('model_id')}"
        )
    if ref_manifest.get("layers") != cand_manifest.get("layers"):
        errors.append(
            f"captured layer list mismatch: ref={len(ref_manifest.get('layers', []))} "
            f"vs cand={len(cand_manifest.get('layers', []))}"
        )
    ref_pids = [p["id"] for p in ref_manifest.get("prompts", [])]
    cand_pids = [p["id"] for p in cand_manifest.get("prompts", [])]
    if ref_pids != cand_pids:
        errors.append(f"prompt IDs mismatch: ref={ref_pids} vs cand={cand_pids}")
    return errors


def _aggregate_diff_entries(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(entries) == 1:
        return dict(entries[0])
    return {
        "shape_mismatch": any(e.get("shape_mismatch") for e in entries),
        "shape": entries[0].get("shape"),
        "has_nonfinite": any(e.get("has_nonfinite") for e in entries),
        "max_abs": max(e["max_abs"] for e in entries),
        "reference_scale": max(e["reference_scale"] for e in entries),
        "max_rel": max(e["max_rel"] for e in entries),
        "mse": sum(e["mse"] for e in entries) / len(entries),
        "rms": math.sqrt(sum(e["mse"] for e in entries) / len(entries)),
        "cos_sim": min(e["cos_sim"] for e in entries),
    }


def compare_captures(
    ref_prefix: Path | str,
    cand_prefix: Path | str,
    *,
    rel_tol: float = DEFAULT_REL_TOLERANCE,
    abs_tol: Optional[float] = None,
    allow_cpu_candidate: bool = False,
    output_json: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Compare reference and candidate parity captures and grade every layer + logits."""
    ref_manifest = json.loads(Path(f"{ref_prefix}.json").read_text(encoding="utf-8"))
    cand_manifest = json.loads(Path(f"{cand_prefix}.json").read_text(encoding="utf-8"))

    comp_errors = check_comparable(
        ref_manifest, cand_manifest, allow_cpu_candidate=allow_cpu_candidate
    )
    if comp_errors:
        raise ValueError("Captures are not comparable:\n  - " + "\n  - ".join(comp_errors))

    ref_per_prompt = ref_manifest.get("storage") == "per_prompt"
    cand_per_prompt = cand_manifest.get("storage") == "per_prompt"
    ref_single = None if ref_per_prompt else st_load_file(f"{ref_prefix}.safetensors")
    cand_single = None if cand_per_prompt else st_load_file(f"{cand_prefix}.safetensors")

    pids = [p["id"] for p in ref_manifest["prompts"]]
    layer_names: List[str] = list(ref_manifest["layers"])

    # Stream one prompt at a time so 50-prompt comparisons use <200 MB RAM
    logits_per_prompt: List[Dict[str, Any]] = []
    layer_per_prompt: Dict[str, List[Dict[str, Any]]] = {lname: [] for lname in layer_names}
    prompt_verdicts: List[Dict[str, Any]] = []
    top1_total_pos = 0
    top1_total_agree = 0
    top1_total_rounding = 0
    top1_total_real = 0
    top1_real_details: List[Dict[str, Any]] = []
    top1_rounding_details: List[Dict[str, Any]] = []
    max_tie_gap = 0.0

    for pid in pids:
        ref_t = (
            st_load_file(str(Path(f"{ref_prefix}_prompts") / f"{pid}.safetensors"))
            if ref_per_prompt
            else ref_single
        )
        cand_t = (
            st_load_file(str(Path(f"{cand_prefix}_prompts") / f"{pid}.safetensors"))
            if cand_per_prompt
            else cand_single
        )
        assert ref_t is not None and cand_t is not None

        key = f"{pid}/logits"
        d = tensor_diff(ref_t[key], cand_t[key])
        t1 = top1_agreement(ref_t[key], cand_t[key], d["rms"])
        logits_per_prompt.append({"prompt_id": pid, "diff": d, "top1": t1})
        top1_total_pos += t1["positions"]
        top1_total_agree += t1["agree"]
        top1_total_rounding += t1["explained_by_rounding"]
        top1_total_real += t1["real_disagreements"]
        max_tie_gap = max(max_tie_gap, t1["tie_gap"])
        for item in t1["real_disagreement_details"]:
            top1_real_details.append({"prompt_id": pid, **item})
        for item in t1["rounding_flip_details"]:
            top1_rounding_details.append({"prompt_id": pid, **item})

        p_worst_layer = ""
        p_worst_rel = -1.0
        p_layers_pass = True
        for lname in layer_names:
            ld = tensor_diff(ref_t[f"{pid}/module/{lname}"], cand_t[f"{pid}/module/{lname}"])
            layer_per_prompt[lname].append(ld)
            if ld["max_rel"] > p_worst_rel:
                p_worst_rel = ld["max_rel"]
                p_worst_layer = lname
            if tolerance_breaches(ld, rel_tol=rel_tol, abs_tol=abs_tol):
                p_layers_pass = False

        p_lg_pass = (not tolerance_breaches(d, rel_tol=rel_tol, abs_tol=abs_tol)) and (
            t1["real_disagreements"] == 0
        )
        prompt_verdicts.append(
            {
                "id": pid,
                "positions": t1["positions"],
                "logits_max_rel": round(d["max_rel"], 6),
                "logits_rms": round(d["rms"], 6),
                "logits_cos_sim": round(d["cos_sim"], 6),
                "worst_layer": p_worst_layer,
                "worst_layer_max_rel": round(p_worst_rel, 6),
                "top1_agree": t1["agree"],
                "real_disagreements": t1["real_disagreements"],
                "pass": bool(p_layers_pass and p_lg_pass),
            }
        )
        if ref_per_prompt:
            del ref_t
        if cand_per_prompt:
            del cand_t

    logits_agg = _aggregate_diff_entries([p["diff"] for p in logits_per_prompt])
    logits_breaches = tolerance_breaches(logits_agg, rel_tol=rel_tol, abs_tol=abs_tol)
    if top1_total_real > 0:
        logits_breaches.append(f"top1 real_disagreements={top1_total_real}")

    top1_agg = {
        "positions": top1_total_pos,
        "agree": top1_total_agree,
        "agree_rate": (top1_total_agree / top1_total_pos) if top1_total_pos > 0 else 1.0,
        "tie_gap": max_tie_gap,
        "explained_by_rounding": top1_total_rounding,
        "real_disagreements": top1_total_real,
        "real_disagreement_details": top1_real_details,
        "rounding_flip_details": top1_rounding_details,
    }

    # Aggregate every captured layer in exact forward execution order
    layer_reports: List[Dict[str, Any]] = []
    first_failing_layer: Optional[str] = None
    worst_layer_entry: Optional[Dict[str, Any]] = None

    for lname in layer_names:
        agg = _aggregate_diff_entries(layer_per_prompt[lname])
        breaches = tolerance_breaches(agg, rel_tol=rel_tol, abs_tol=abs_tol)
        passed = len(breaches) == 0
        if not passed and first_failing_layer is None:
            first_failing_layer = lname
        row = {
            "layer": lname,
            **agg,
            "pass": passed,
            "breaches": breaches,
        }
        layer_reports.append(row)
        if worst_layer_entry is None or agg["max_rel"] > worst_layer_entry["max_rel"]:
            worst_layer_entry = row

    all_layers_pass = all(r["pass"] for r in layer_reports)
    logits_pass = len(logits_breaches) == 0
    overall_pass = all_layers_pass and logits_pass

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": ref_manifest["model_id"],
        "model_type": ref_manifest.get("model_type", ""),
        "probe_sha256": ref_manifest["probe_sha256"],
        "comparison_mode": (
            "independent_reference"
            if ref_manifest.get("independent_reference")
            else "hardware_parity"
        ),
        "independent_reference": bool(ref_manifest.get("independent_reference", False)),
        "tolerances": {"rel_tol": rel_tol, "abs_tol": abs_tol},
        "reference": {
            "device": ref_manifest["device"],
            "backend": ref_manifest["backend"],
            "evidence": ref_manifest["evidence"],
        },
        "candidate": {
            "device": cand_manifest["device"],
            "backend": cand_manifest["backend"],
            "evidence": cand_manifest["evidence"],
        },
        "verdict": "PASS" if overall_pass else "FAIL",
        "num_prompts": len(prompt_verdicts),
        "prompts_passed": sum(1 for p in prompt_verdicts if p["pass"]),
        "num_layers": len(layer_reports),
        "layers_passed": sum(1 for r in layer_reports if r["pass"]),
        "first_failing_layer": first_failing_layer,
        "worst_layer": (
            {
                "layer": worst_layer_entry["layer"],
                "max_rel": worst_layer_entry["max_rel"],
                "max_abs": worst_layer_entry["max_abs"],
                "rms": worst_layer_entry["rms"],
                "cos_sim": worst_layer_entry["cos_sim"],
            }
            if worst_layer_entry is not None
            else None
        ),
        "logits": {
            **logits_agg,
            "pass": logits_pass,
            "breaches": logits_breaches,
            "top1": top1_agg,
        },
        "prompts": prompt_verdicts,
        "layers": layer_reports,
    }

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def format_report(report: Dict[str, Any], *, max_rows: Optional[int] = None) -> str:
    """Format a plain-text parity report table matching tpu-agent-suite."""
    lines: List[str] = []
    lines.append("=" * 88)
    lines.append(
        f"Siphon Layer-by-Layer Parity Report | model={report['model_id']} "
        f"({report['model_type']}) | mode={report['comparison_mode']}"
    )
    lines.append(
        f"  probe_sha256={report['probe_sha256']} | "
        f"ref={report['reference']['device']} ({report['reference']['backend']}) | "
        f"cand={report['candidate']['device']} ({report['candidate']['backend']})"
    )
    lines.append(
        f"  rel_tol={report['tolerances']['rel_tol']:.3f} | "
        f"torch_tpu_imported(ref/cand)="
        f"{report['reference']['evidence'].get('torch_tpu_imported')}/"
        f"{report['candidate']['evidence'].get('torch_tpu_imported')}"
    )
    lines.append("-" * 88)
    lines.append(f"{'Layer':<24} {'max_rel':>10} {'max_abs':>10} {'rms':>10} {'cos_sim':>10}  {'Status'}")
    lines.append("-" * 88)

    layers = report["layers"]
    if max_rows is not None and len(layers) > max_rows:
        half = max_rows // 2
        display = layers[:half] + [None] + layers[-(max_rows - half) :]
    else:
        display = list(layers)

    for row in display:
        if row is None:
            lines.append(f"{'...':<24}")
            continue
        status = "PASS" if row["pass"] else f"FAIL ({'; '.join(row['breaches'])})"
        lines.append(
            f"{row['layer']:<24} {row['max_rel']:>10.5f} {row['max_abs']:>10.5f} "
            f"{row['rms']:>10.5f} {row['cos_sim']:>10.6f}  {status}"
        )

    lines.append("-" * 88)
    lg = report["logits"]
    lg_status = "PASS" if lg["pass"] else f"FAIL ({'; '.join(lg['breaches'])})"
    lines.append(
        f"{'logits':<24} {lg['max_rel']:>10.5f} {lg['max_abs']:>10.5f} "
        f"{lg['rms']:>10.5f} {lg['cos_sim']:>10.6f}  {lg_status}"
    )
    t1 = lg["top1"]
    lines.append(
        f"  top-1 agree: {t1['agree']}/{t1['positions']} ({t1['agree_rate']*100:.1f}%) | "
        f"rounding_flips={t1['explained_by_rounding']} (tie_gap={t1['tie_gap']:.4f}) | "
        f"real_disagreements={t1['real_disagreements']}"
    )
    if report["worst_layer"] is not None:
        wl = report["worst_layer"]
        lines.append(
            f"  worst layer: {wl['layer']} "
            f"(max_rel={wl['max_rel']:.5f}, max_abs={wl['max_abs']:.5f}, cos_sim={wl['cos_sim']:.6f})"
        )
    if report["first_failing_layer"] is not None:
        lines.append(f"  first failing layer: {report['first_failing_layer']}")
    lines.append(
        f"  VERDICT: {report['verdict']} "
        f"({report['layers_passed']}/{report['num_layers']} layers passed, "
        f"{report.get('prompts_passed', 1)}/{report.get('num_prompts', 1)} prompts passed)"
    )
    lines.append("=" * 88)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Isolated two-process CPU-reference vs TPU-candidate orchestrator
# ---------------------------------------------------------------------------


def run_full_parity(
    model_dir: Path | str,
    work_dir: Path | str,
    *,
    model_id: Optional[str] = None,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    use_chat_template: bool = True,
    max_probe_tokens: int = 64,
    cpu_hbm_expert_gb: float = 1.5,
    tpu_hbm_expert_gb: float = 6.5,
    max_ctx: int = 256,
    cache_dir: Optional[str | Path] = None,
    rel_tol: float = DEFAULT_REL_TOLERANCE,
    abs_tol: Optional[float] = None,
    output_json: Optional[Path | str] = None,
    keep_captures: bool = False,
    allow_cpu_candidate: bool = False,
    tpu_fp32_precision: Optional[str] = None,
    in_process_candidate: bool = False,
    reuse_reference: bool = True,
) -> Dict[str, Any]:
    """Run full probe -> isolated CPU ref -> TPU cand -> compare workflow.

    Set `in_process_candidate=True` inside interactive notebooks (such as Colab
    TPU v5e-1) where the current Python kernel already holds the exclusive PJRT
    TPU device lock, while still isolating the CPU reference in a separate
    subprocess with `SIPHON_FORCE_CPU=1` and `TORCH_DEVICE_BACKEND_AUTOLOAD=0`.
    """
    wdir = Path(work_dir).expanduser()
    wdir.mkdir(parents=True, exist_ok=True)
    probe_dir = wdir / "probe"
    ref_prefix = wdir / "reference"
    cand_prefix = wdir / "candidate"

    print(f"[parity] Step 1/4: Building frozen probe in {probe_dir}", flush=True)
    p_manifest = build_probe_from_model_dir(
        model_dir,
        probe_dir,
        model_id=model_id,
        prompts=prompts,
        use_chat_template=use_chat_template,
        max_probe_tokens=max_probe_tokens,
    )
    resolved_id = p_manifest["model_id"]
    print(
        f"[parity] Frozen probe ready: model={resolved_id}, "
        f"sha256={p_manifest['probe_sha256']}, "
        f"tokens={[p['num_tokens'] for p in p_manifest['prompts']]}",
        flush=True,
    )

    def _spawn_capture(role: str, hbm_gb: float, out_prefix: Path, force_cpu: bool) -> None:
        cmd = [
            sys.executable,
            "-m",
            "siphon.cli",
            "parity",
            "--mode",
            "capture",
            "--role",
            role,
            "--model-dir",
            str(model_dir),
            "--probe-dir",
            str(probe_dir),
            "--out-prefix",
            str(out_prefix),
            "--label",
            resolved_id,
            "--hbm-expert-gb",
            str(hbm_gb),
            "--max-ctx",
            str(max_ctx),
        ]
        if cache_dir is not None:
            cmd.extend(["--cache-dir", str(cache_dir)])
        if allow_cpu_candidate and role == "candidate":
            cmd.append("--allow-cpu-candidate")
        if tpu_fp32_precision and role == "candidate":
            cmd.extend(["--tpu-fp32-precision", tpu_fp32_precision])
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if force_cpu:
            env["SIPHON_FORCE_CPU"] = "1"
            env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        else:
            env.pop("SIPHON_FORCE_CPU", None)
            env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
        tail: List[str] = []
        with subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail.append(line)
                if len(tail) > 40:
                    tail.pop(0)
            rc = proc.wait()
        if rc != 0:
            snippet = "".join(tail).strip()
            raise RuntimeError(
                f"Parity capture subprocess ({role}) failed with exit code {rc}.\n"
                f"Command: {' '.join(cmd)}\n"
                f"Last output:\n{snippet}"
            )

    can_reuse_ref = False
    ref_json = Path(f"{ref_prefix}.json")
    if reuse_reference and ref_json.exists():
        try:
            ref_meta = json.loads(ref_json.read_text(encoding="utf-8"))
            storage = ref_meta.get("storage", "single_file")
            data_ok = (
                Path(f"{ref_prefix}_prompts").is_dir()
                if storage == "per_prompt"
                else Path(f"{ref_prefix}.safetensors").exists()
            )
            if (
                data_ok
                and ref_meta.get("role") == "reference"
                and ref_meta.get("device") == "cpu"
                and ref_meta.get("probe_sha256") == p_manifest["probe_sha256"]
            ):
                can_reuse_ref = True
        except (OSError, json.JSONDecodeError):
            can_reuse_ref = False

    if can_reuse_ref:
        print(
            f"[parity] Step 2/4: Reusing cached CPU reference in {ref_json} "
            f"(probe_sha256={p_manifest['probe_sha256']})",
            flush=True,
        )
    else:
        print(
            "[parity] Step 2/4: Capturing CPU reference (isolated process, SIPHON_FORCE_CPU=1)...",
            flush=True,
        )
        _spawn_capture("reference", cpu_hbm_expert_gb, ref_prefix, force_cpu=True)

    if in_process_candidate:
        print(
            "[parity] Step 3/4: Capturing TPU candidate (in-process, strict SIPHON_PRECISION=parity)...",
            flush=True,
        )
        prev_prec = os.environ.get("SIPHON_PRECISION")
        os.environ["SIPHON_PRECISION"] = "parity"
        try:
            capture_from_model_dir(
                model_dir,
                probe_dir,
                cand_prefix,
                role="candidate",
                model_id=resolved_id,
                hbm_expert_gb=tpu_hbm_expert_gb,
                max_ctx=max_ctx,
                cache_dir=cache_dir,
                allow_cpu_candidate=allow_cpu_candidate,
                tpu_fp32_precision=tpu_fp32_precision,
            )
        finally:
            if prev_prec is None:
                os.environ.pop("SIPHON_PRECISION", None)
            else:
                os.environ["SIPHON_PRECISION"] = prev_prec
            if not allow_cpu_candidate:
                from siphon.kernels import configure_tpu_precision

                configure_tpu_precision(True)
    else:
        print(
            "[parity] Step 3/4: Capturing TPU candidate (isolated process, torch_tpu + tpu-sync)...",
            flush=True,
        )
        _spawn_capture("candidate", tpu_hbm_expert_gb, cand_prefix, force_cpu=allow_cpu_candidate)

    print("[parity] Step 4/4: Comparing activations layer-by-layer...", flush=True)
    report_path = Path(output_json) if output_json is not None else (wdir / "parity_report.json")
    report = compare_captures(
        ref_prefix,
        cand_prefix,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        allow_cpu_candidate=allow_cpu_candidate,
        output_json=report_path,
    )
    if report_path != (wdir / "parity_report.json"):
        (wdir / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not keep_captures:
        for p in (Path(f"{ref_prefix}.safetensors"), Path(f"{cand_prefix}.safetensors")):
            if p.exists():
                p.unlink()
        for d in (Path(f"{ref_prefix}_prompts"), Path(f"{cand_prefix}_prompts")):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

    print(format_report(report), flush=True)
    return report
