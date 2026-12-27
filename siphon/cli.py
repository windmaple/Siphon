"""CLI entry point for Siphon (run, bench, eval50, parity, serve, download)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def _cmd_download(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    target = Path(args.output_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    print(f"[siphon] Downloading {args.repo_id} -> {target}")
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(target),
        ignore_patterns=args.ignore or None,
    )
    print(f"[siphon] Download complete: {target}")


def _cmd_run(args: argparse.Namespace) -> None:
    from siphon.engine import SiphonEngine

    engine = SiphonEngine(
        args.model_dir,
        hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        use_tpu_sync=not args.no_tpu_sync,
        enable_shm=args.enable_shm,
    )
    try:
        text, _, stats = engine.generate(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            use_chat_template=not args.raw_prompt,
        )
        print("\n=== Response ===")
        print(text)
        print("\n=== Telemetry ===")
        print(stats.summary())
    finally:
        engine.close()


def _cmd_bench(args: argparse.Namespace) -> None:
    from siphon.engine import SiphonEngine

    engine = SiphonEngine(
        args.model_dir,
        hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        use_tpu_sync=not args.no_tpu_sync,
        enable_shm=args.enable_shm,
    )
    try:
        # Warmup (compiles XLA/Pallas kernels for target prompt bucket + warms HBM expert cache)
        print("[siphon] Running warmup pass...")
        _, _, w_stats = engine.generate(
            args.prompt, max_new_tokens=4, temperature=0.0, use_chat_template=True
        )
        print(f"[siphon] Warmup: {w_stats.summary()}")
        engine.reset_telemetry()

        # Timed benchmark pass
        print(f"[siphon] Running benchmark ({args.max_tokens} decode tokens)...")
        text, _, stats = engine.generate(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=0.0,
            use_chat_template=True,
        )
        print("\n=== Output ===")
        print(text)
        print("\n=== Benchmark ===")
        print(stats.summary())
    finally:
        engine.close()


def _cmd_eval50(args: argparse.Namespace) -> None:
    from siphon.engine import SiphonEngine
    from siphon.eval_suite import run_eval_suite

    engine = SiphonEngine(
        args.model_dir,
        hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        use_tpu_sync=not args.no_tpu_sync,
        enable_shm=args.enable_shm,
    )
    try:
        label = args.label or Path(args.model_dir).name
        run_eval_suite(
            engine,
            model_label=label,
            output_json=args.output_json,
            reasoning_effort=args.reasoning_effort,
            thinking_max_tokens=args.thinking_max_tokens,
            system_prompt=args.system_prompt,
            verbose=True,
        )
    finally:
        engine.close()


def _cmd_parity(args: argparse.Namespace) -> None:
    # Parity verification always uses strict IEEE-FP32 precision unless explicitly overridden
    os.environ.setdefault("SIPHON_PRECISION", "parity")
    # Ensure parent orchestrator / probe / compare / CPU-reference never claim the TPU chip
    if args.mode in ("full", "probe", "compare") or (
        args.mode == "capture" and (args.role == "reference" or args.allow_cpu_candidate)
    ):
        os.environ.setdefault("SIPHON_FORCE_CPU", "1")
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    from siphon.parity import (
        DEFAULT_PROMPTS,
        build_probe_from_model_dir,
        capture_from_model_dir,
        compare_captures,
        format_report,
        run_full_parity,
    )

    if args.eval50_prompts:
        from siphon.eval_suite import EVAL_SUITE_50

        prompts = [item.prompt for item in EVAL_SUITE_50]
    else:
        prompts = args.prompts if args.prompts else DEFAULT_PROMPTS
    if args.mode == "probe":
        if not args.model_dir or not args.probe_dir:
            raise SystemExit("--mode probe requires --model-dir and --probe-dir")
        manifest = build_probe_from_model_dir(
            args.model_dir,
            args.probe_dir,
            model_id=args.label,
            prompts=prompts,
            use_chat_template=not args.raw_prompt,
            max_probe_tokens=args.max_probe_tokens,
        )
        print(
            f"[parity] Probe written to {args.probe_dir} "
            f"(model={manifest['model_id']}, sha256={manifest['probe_sha256']})"
        )
        return

    if args.mode == "capture":
        if not args.model_dir or not args.probe_dir or not args.out_prefix or not args.role:
            raise SystemExit(
                "--mode capture requires --role, --model-dir, --probe-dir, and --out-prefix"
            )
        manifest = capture_from_model_dir(
            args.model_dir,
            args.probe_dir,
            args.out_prefix,
            role=args.role,
            model_id=args.label,
            hbm_expert_gb=args.hbm_expert_gb,
            max_ctx=args.max_ctx,
            cache_dir=args.cache_dir,
            enable_shm=args.enable_shm,
            allow_cpu_candidate=args.allow_cpu_candidate,
            tpu_fp32_precision=args.tpu_fp32_precision,
        )
        print(
            f"[parity] Capture complete ({manifest['role']} on {manifest['device']} / "
            f"{manifest['backend']}): {len(manifest['layers'])} layers in "
            f"{manifest['evidence']['capture_wall_s']:.2f}s"
        )
        return

    if args.mode == "compare":
        if not args.reference or not args.candidate:
            raise SystemExit("--mode compare requires --reference and --candidate")
        report = compare_captures(
            args.reference,
            args.candidate,
            rel_tol=args.rel_tol,
            abs_tol=args.abs_tol,
            allow_cpu_candidate=args.allow_cpu_candidate,
            output_json=args.output_json,
        )
        print(format_report(report))
        if report["verdict"] != "PASS":
            raise SystemExit(1)
        return

    # Full end-to-end isolated CPU-reference vs TPU-candidate workflow
    if not args.model_dir:
        raise SystemExit("--mode full requires --model-dir")
    work_dir = args.work_dir or str(Path.cwd() / "parity_work" / (args.label or Path(args.model_dir).stem))
    report = run_full_parity(
        args.model_dir,
        work_dir,
        model_id=args.label,
        prompts=prompts,
        use_chat_template=not args.raw_prompt,
        max_probe_tokens=args.max_probe_tokens,
        cpu_hbm_expert_gb=args.cpu_hbm_expert_gb,
        tpu_hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        rel_tol=args.rel_tol,
        abs_tol=args.abs_tol,
        output_json=args.output_json,
        keep_captures=args.keep_captures,
        allow_cpu_candidate=args.allow_cpu_candidate,
        tpu_fp32_precision=args.tpu_fp32_precision,
    )
    if report["verdict"] != "PASS":
        raise SystemExit(1)


def _cmd_serve(args: argparse.Namespace) -> None:
    from siphon.engine import SiphonEngine
    from siphon.server import serve_engine

    engine = SiphonEngine(
        args.model_dir,
        hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        use_tpu_sync=not args.no_tpu_sync,
        enable_shm=args.enable_shm,
    )
    model_name = args.model_name or Path(args.model_dir).name
    try:
        serve_engine(engine, model_name=model_name, host=args.host, port=args.port)
    finally:
        engine.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="siphon",
        description="Siphon: 3-tier MoE and dense-slab inference engine for Cloud TPU using TorchTPU and google/tpu-sync",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download a HuggingFace model to ~/data/models")
    p_dl.add_argument("repo_id", help="HuggingFace repo ID (e.g. thinkingmachines/Inkling-2-Mini)")
    p_dl.add_argument("--output-dir", required=True, help="Local destination directory")
    p_dl.add_argument("--ignore", nargs="*", default=[], help="Optional glob patterns to ignore")
    p_dl.set_defaults(func=_cmd_download)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model-dir", required=True, help="Path to HF model directory")
        p.add_argument("--hbm-expert-gb", type=float, default=7.5, help="TPU HBM expert cache budget (GiB)")
        p.add_argument("--max-ctx", type=int, default=4096, help="Max sequence context length")
        p.add_argument("--cache-dir", default=None, help="Optional packed expert cache directory")
        p.add_argument("--no-tpu-sync", action="store_true", help="Disable tpu-sync DMA (use fallback)")
        p.add_argument("--enable-shm", action="store_true", help="Enable /dev/shm warm cache persistence")

    p_run = sub.add_parser("run", help="Run single-prompt generation")
    add_common(p_run)
    p_run.add_argument("--prompt", required=True, help="Input prompt")
    p_run.add_argument("--max-tokens", type=int, default=64)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-p", type=float, default=0.95)
    p_run.add_argument("--raw-prompt", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser("bench", help="Warmup + timed decode benchmark")
    add_common(p_bench)
    p_bench.add_argument(
        "--prompt",
        default="Explain how Mixture-of-Experts models work in three concise sentences.",
    )
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.set_defaults(func=_cmd_bench)

    p_eval = sub.add_parser("eval50", help="Run 50-prompt medium-complexity correctness suite")
    add_common(p_eval)
    p_eval.add_argument("--label", default=None, help="Display label for the model")
    p_eval.add_argument("--output-json", default=None, help="Path to write full JSON results")
    p_eval.add_argument(
        "--reasoning-effort",
        type=float,
        default=0.0,
        help="Enable native model thinking channel when > 0.0 (e.g. 1.0 for full chain-of-thought)",
    )
    p_eval.add_argument(
        "--thinking-max-tokens",
        type=int,
        default=1024,
        help="Max tokens per prompt when --reasoning-effort > 0.0 (default: 1024)",
    )
    p_eval.add_argument(
        "--system-prompt",
        default=None,
        help="Optional system prompt (defaults to concise thinking prompt when --reasoning-effort > 0.0; pass '' to disable)",
    )
    p_eval.set_defaults(func=_cmd_eval50)

    p_par = sub.add_parser(
        "parity",
        help="Teacher-forced layer-by-layer CPU vs TPU activation parity check (tpu-agent-suite method)",
    )
    p_par.add_argument(
        "--mode",
        choices=["full", "probe", "capture", "compare"],
        default="full",
        help="Workflow stage to run (default: full isolated CPU ref vs TPU cand + compare)",
    )
    p_par.add_argument("--model-dir", default=None, help="Path to HF or GGUF model checkpoint")
    p_par.add_argument("--work-dir", default=None, help="Working directory for probe and capture artifacts")
    p_par.add_argument("--probe-dir", default=None, help="Directory containing probe.{json,safetensors}")
    p_par.add_argument("--out-prefix", default=None, help="Output file prefix for --mode capture")
    p_par.add_argument("--role", choices=["reference", "candidate"], default=None)
    p_par.add_argument("--reference", default=None, help="Reference capture prefix for --mode compare")
    p_par.add_argument("--candidate", default=None, help="Candidate capture prefix for --mode compare")
    p_par.add_argument("--label", default=None, help="Display model ID / label")
    p_par.add_argument("--prompts", nargs="*", default=None, help="Override probe prompt(s)")
    p_par.add_argument(
        "--eval50-prompts",
        action="store_true",
        help="Run teacher-forced parity across all 50 prompts from siphon.eval_suite",
    )
    p_par.add_argument("--raw-prompt", action="store_true", help="Do not apply chat template to probe")
    p_par.add_argument("--max-probe-tokens", type=int, default=128)
    p_par.add_argument("--hbm-expert-gb", type=float, default=6.5, help="TPU HBM expert pool budget (GiB)")
    p_par.add_argument("--cpu-hbm-expert-gb", type=float, default=1.5, help="CPU reference pool budget (GiB)")
    p_par.add_argument("--max-ctx", type=int, default=256)
    p_par.add_argument("--cache-dir", default=None)
    p_par.add_argument("--enable-shm", action="store_true")
    p_par.add_argument("--rel-tol", type=float, default=0.05, help="Max relative error tolerance (default: 0.05)")
    p_par.add_argument("--abs-tol", type=float, default=None, help="Optional max absolute error tolerance")
    p_par.add_argument("--output-json", default=None, help="Path to write parity_report.json")
    p_par.add_argument("--keep-captures", action="store_true", help="Keep raw .safetensors activation dumps")
    p_par.add_argument("--allow-cpu-candidate", action="store_true", help="Allow CPU candidate (for local tests)")
    p_par.add_argument(
        "--tpu-fp32-precision",
        choices=["medium", "high", "highest"],
        default=None,
        help="Optional TorchTPU float32_matmul_precision override (default: production TorchTPU default)",
    )
    p_par.set_defaults(func=_cmd_parity)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server")
    add_common(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--model-name", default=None)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
