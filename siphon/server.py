"""OpenAI-compatible HTTP server for Siphon."""

from __future__ import annotations

import time
from typing import Dict, List, Optional
import uuid

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from siphon.engine import SiphonEngine, format_chat_prompt


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "siphon"
    messages: List[ChatMessage]
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 0.95


def create_app(engine: SiphonEngine, model_name: str) -> FastAPI:
    app = FastAPI(title="Siphon Inference Server", version="0.1.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": model_name,
            "model_type": engine.model_type,
            "expert_backend": engine.model.expert_pool.backend_name,
            "telemetry": engine.model.expert_pool.telemetry.summary(),
        }

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "owned_by": "siphon",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        prompt = format_chat_prompt(
            engine.model_type,
            [{"role": m.role, "content": m.content} for m in req.messages],
        )
        text, gen_ids, stats = engine.generate(
            prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            use_chat_template=False,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.generated_tokens,
                "total_tokens": stats.prompt_tokens + stats.generated_tokens,
            },
            "siphon_stats": stats.summary(),
        }

    return app


def serve_engine(
    engine: SiphonEngine,
    model_name: str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    app = create_app(engine, model_name)
    uvicorn.run(app, host=host, port=port)
