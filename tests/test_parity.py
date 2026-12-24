"""Unit and integration tests for Siphon layer-by-layer numerical parity harness."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file as st_save_file
import torch

from siphon.parity import (
    LayerCaptureContext,
    capture_engine,
    compare_captures,
    format_report,
    load_probe,
    record_layer,
    tensor_diff,
    top1_agreement,
    write_probe,
)
from siphon.tpu_sync_pool import HAS_TORCH_TPU


def test_probe_write_load_and_tamper_detection(tmp_path: Path) -> None:
    manifest = write_probe(
        tmp_path / "probe",
        model_id="tiny-test",
        model_type="qwen4_moe",
        prompts_tokens=[("hello", "hello", [1, 2, 3, 4])],
    )
    loaded_manifest, tensors = load_probe(tmp_path / "probe")
    assert loaded_manifest["probe_sha256"] == manifest["probe_sha256"]
    assert tensors["p0/input_ids"].tolist() == [1, 2, 3, 4]

    # Tampering with input_ids must fail integrity check
    st_save_file({"p0/input_ids": torch.tensor([1, 2, 3, 99], dtype=torch.int64)}, str(tmp_path / "probe/probe.safetensors"))
    with pytest.raises(ValueError, match="Probe integrity mismatch"):
        load_probe(tmp_path / "probe")


def test_tensor_diff_and_top1_margin_awareness() -> None:
    ref = torch.tensor([[10.0, 2.0, -4.0], [5.0, 4.99, 0.0]], dtype=torch.float32)
    # Within bf16 noise floor: pos 0 agrees; pos 1 flips inside tie_gap (margin=0.01)
    cand = torch.tensor([[10.05, 1.98, -3.99], [4.98, 5.01, 0.01]], dtype=torch.float32)
    diff = tensor_diff(ref, cand)
    assert not diff["has_nonfinite"]
    assert diff["max_rel"] < 0.01
    assert diff["cos_sim"] > 0.9999

    t1 = top1_agreement(ref, cand, rms=diff["rms"])
    assert t1["positions"] == 2
    assert t1["agree"] == 1
    assert t1["explained_by_rounding"] == 1
    assert t1["real_disagreements"] == 0

    # Large margin flip (realistic vocab width so one flipped logit doesn't dominate global RMS)
    ref_wide = torch.zeros((2, 64), dtype=torch.float32)
    ref_wide[0, 0] = 10.0
    ref_wide[0, 1] = 2.0  # margin = 8.0
    ref_wide[1, 0] = 5.0
    cand_bad = ref_wide.clone()
    cand_bad[0, 1] = 12.0
    diff_bad = tensor_diff(ref_wide, cand_bad)
    t1_bad = top1_agreement(ref_wide, cand_bad, rms=diff_bad["rms"])
    assert t1_bad["real_disagreements"] == 1
    assert t1_bad["real_disagreement_details"][0]["pos"] == 0

    # Non-finite values must be caught
    cand_nan = ref.clone()
    cand_nan[0, 0] = float("nan")
    assert tensor_diff(ref, cand_nan)["has_nonfinite"] is True


class _TinyParityModel:
    """Minimal multi-layer model using `record_layer` for parity harness tests."""

    def __init__(self, device: torch.device, inject_bug_at_layer: int = -1):
        self.device = device
        self.inject_bug_at_layer = inject_bug_at_layer
        g = torch.Generator(device="cpu").manual_seed(42)
        self.embed = torch.randn((32, 16), generator=g, dtype=torch.float32).to(device)
        self.weights = [
            (torch.randn((16, 16), generator=g, dtype=torch.float32) * 0.2).to(device)
            for _ in range(4)
        ]
        self.head = (torch.randn((32, 16), generator=g, dtype=torch.float32) * 0.2).to(device)
        self.expert_pool = None

    def create_cache(self, max_ctx: int = 64):
        return SimpleNamespace(max_ctx=max_ctx)

    def forward(self, token_ids, cache, return_last_only: bool = True) -> torch.Tensor:
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device)
        h = self.embed[ids]
        record_layer("embed", h)
        for il, w in enumerate(self.weights):
            h = h + torch.matmul(h.to(torch.bfloat16), w.to(torch.bfloat16).t()).to(torch.float32)
            if il == self.inject_bug_at_layer:
                h = h + 5.0
            record_layer(f"layer.{il:02d}", h)
        h_sel = h[-1:] if return_last_only else h
        return torch.matmul(h_sel.to(torch.bfloat16), self.head.to(torch.bfloat16).t()).to(torch.float32)


def test_layer_capture_and_bug_localization(tmp_path: Path) -> None:
    probe_dir = tmp_path / "probe"
    write_probe(
        probe_dir,
        model_id="tiny-model",
        model_type="tiny",
        prompts_tokens=[("p", "p", [1, 5, 7, 12, 3])],
    )

    cpu = torch.device("cpu")
    ref_engine = SimpleNamespace(model=_TinyParityModel(cpu), device=cpu, max_ctx=64, model_type="tiny")
    cand_ok = SimpleNamespace(model=_TinyParityModel(cpu), device=cpu, max_ctx=64, model_type="tiny")
    cand_bug = SimpleNamespace(
        model=_TinyParityModel(cpu, inject_bug_at_layer=2), device=cpu, max_ctx=64, model_type="tiny"
    )

    # Inactive hook is a no-op
    _ = ref_engine.model.forward([1, 2], ref_engine.model.create_cache())

    capture_engine(ref_engine, probe_dir, tmp_path / "ref", role="reference")
    capture_engine(cand_ok, probe_dir, tmp_path / "cand_ok", role="candidate", allow_cpu_candidate=True)
    capture_engine(cand_bug, probe_dir, tmp_path / "cand_bug", role="candidate", allow_cpu_candidate=True)

    rep_ok = compare_captures(
        tmp_path / "ref",
        tmp_path / "cand_ok",
        allow_cpu_candidate=True,
        output_json=tmp_path / "ok.json",
    )
    assert rep_ok["verdict"] == "PASS"
    assert rep_ok["num_layers"] == 5  # embed + layer.00..03
    assert rep_ok["first_failing_layer"] is None
    assert "VERDICT: PASS" in format_report(rep_ok)
    assert json.loads((tmp_path / "ok.json").read_text())["verdict"] == "PASS"

    rep_bug = compare_captures(tmp_path / "ref", tmp_path / "cand_bug", allow_cpu_candidate=True)
    assert rep_bug["verdict"] == "FAIL"
    assert rep_bug["first_failing_layer"] == "layer.02"

    # Without allow_cpu_candidate, CPU candidate must be rejected by comparability check
    with pytest.raises(ValueError, match="not comparable"):
        compare_captures(tmp_path / "ref", tmp_path / "cand_ok", allow_cpu_candidate=False)


@pytest.mark.skipif(not HAS_TORCH_TPU, reason="Requires TorchTPU hardware")
def test_tiny_model_cpu_vs_tpu_layer_parity(tmp_path: Path) -> None:
    probe_dir = tmp_path / "probe"
    write_probe(
        probe_dir,
        model_id="tiny-tpu-parity",
        model_type="tiny",
        prompts_tokens=[("p", "p", [1, 4, 9, 15, 22, 3])],
    )

    cpu = torch.device("cpu")
    tpu = torch.device("tpu")
    ref_engine = SimpleNamespace(model=_TinyParityModel(cpu), device=cpu, max_ctx=64, model_type="tiny")
    cand_engine = SimpleNamespace(model=_TinyParityModel(tpu), device=tpu, max_ctx=64, model_type="tiny")

    capture_engine(ref_engine, probe_dir, tmp_path / "ref", role="reference")
    capture_engine(cand_engine, probe_dir, tmp_path / "cand", role="candidate")

    rep = compare_captures(tmp_path / "ref", tmp_path / "cand")
    assert rep["verdict"] == "PASS"
    assert rep["candidate"]["device"] == "tpu"
    assert rep["candidate"]["evidence"]["torch_tpu_imported"] is True
    assert rep["logits"]["top1"]["real_disagreements"] == 0
