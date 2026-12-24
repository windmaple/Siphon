"""CLI entry point for Siphon (run, bench, serve, download)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from siphon.engine import SiphonEngine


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
    engine = SiphonEngine(
        args.model_dir,
        hbm_expert_gb=args.hbm_expert_gb,
        max_ctx=args.max_ctx,
        cache_dir=args.cache_dir,
        use_tpu_sync=not args.no_tpu_sync,
        enable_shm=args.enable_shm,
    )
    try:
        # Warmup (compiles XLA kernels + warms HBM expert cache)
        print("[siphon] Running warmup pass...")
        _, _, w_stats = engine.generate(
            "Hello!", max_new_tokens=4, temperature=0.0, use_chat_template=True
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
            verbose=True,
        )
    finally:
        engine.close()


def _cmd_serve(args: argparse.Namespace) -> None:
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
    serve_engine(engine, model_name=model_name, host=args.host, port=args.port)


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
    p_eval.set_defaults(func=_cmd_eval50)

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
