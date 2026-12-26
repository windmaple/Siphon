"""Unified Siphon inference engine (TorchTPU + google/tpu-sync)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

from siphon.gguf_io import GgufModelReader, build_tokenizer_from_gguf
from siphon.models.deepseek_v41 import DeepSeekV41Model
from siphon.models.gemma4 import Gemma4Model
from siphon.models.glimmer import GlimmerModel
from siphon.models.glm54 import GlmLoopModel
from siphon.models.hy4flash import Hy4FlashModel
from siphon.models.inkling2 import Inkling2Model
from siphon.models.ling32 import Ling32Model
from siphon.models.nemochonk import NemoChonkModel, TekkenTokenizer
from siphon.models.qwen36 import Qwen36Model
from siphon.models.qwen4 import Qwen4Model
from siphon.sk_container_io import SkContainerReader
from siphon.tpu_sync_pool import get_device, sync_device


@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    expert_telemetry: str
    backend: str

    @property
    def prefill_tok_s(self) -> float:
        return self.prompt_tokens / self.prefill_s if self.prefill_s > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        return self.generated_tokens / self.decode_s if self.decode_s > 0 else 0.0

    def summary(self) -> str:
        return (
            f"prefill={self.prompt_tokens} tok in {self.prefill_s:.2f}s ({self.prefill_tok_s:.1f} tok/s) | "
            f"decode={self.generated_tokens} tok in {self.decode_s:.2f}s ({self.decode_tok_s:.2f} tok/s) | "
            f"backend={self.backend} | {self.expert_telemetry}"
        )


def load_tokenizer(model_dir: Path):
    """Load HF tokenizer.json (checking root and tokenizer-compat subdir).

    Supports both `tokenizers < 1.0` and `tokenizers >= 1.0` (`.compile()`).
    """
    candidates = [
        model_dir / "tokenizer.json",
        model_dir / "tokenizer-compat" / "tokenizer.json",
    ]
    for p in candidates:
        if p.exists():
            tok = Tokenizer.from_file(str(p))
            if hasattr(tok, "compile") and not hasattr(tok, "encode"):
                tok = tok.compile()
            return tok
    raise FileNotFoundError(
        f"No tokenizer.json found in {model_dir} (checked {[str(c) for c in candidates]})"
    )


def format_chat_prompt(
    model_type: str, messages: Sequence[Dict[str, str]], reasoning_effort: float = 0.0
) -> str:
    """Format OpenAI-style chat messages using model-native chat tokens."""
    if model_type in ("qwen4_moe", "qwen4_exp", "qwen4exp", "qwen3_5_moe", "qwen35moe"):
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if reasoning_effort > 0.0:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)
    if model_type == "inkling2_loop":
        role_tok = {
            "user": "<|message_user|>",
            "assistant": "<|message_model|>",
            "system": "<|message_system|>",
            "tool": "<|message_tool|>",
        }
        eff_str = "0" if reasoning_effort == 0.0 else str(reasoning_effort)
        parts = [f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"{role_tok.get(role, '<|message_user|>')}<|content_text|>{content}<|end_message|>")
        if reasoning_effort == 0.0:
            parts.append("<|message_model|><|content_text|>")
        else:
            parts.append("<|message_model|>")
        return "".join(parts)
    if model_type == "glimmer":
        sys_body = (
            "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
            "Knowledge cutoff: 2026-02-28.\n\n"
            "Reasoning strength: 8.\n\n"
            "Use the appropriate recipient for each message:\n\n"
            '- "self": private reasoning and tool planning.\n'
            '- "commentary": user-visible intermediate updates while the assistant will continue working, '
            "including messages sent to the user before or between tool calls.\n"
            '- "user": messages that end the assistant turn, such as a completed response or clarification '
            "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            '# Valid recipients: "self", "commentary", "user".'
        )
        parts = [f"<|begin_of_text|><|start|>system<|message|>{sys_body}<|eot|>"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                continue
            elif role == "assistant":
                parts.append(f"<|start|>assistant to=user<|message|>{content}<|eot|>")
            else:
                parts.append(f"<|start|>{role}<|message|>{content}<|eot|>")
        parts.append("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>")
        return "".join(parts)
    if model_type == "nemochonk":
        parts = ["<s>"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                parts.append(f"[INST]{content}[/INST]")
            elif role == "assistant":
                parts.append(f"{content}</s>")
            elif role == "system":
                parts.append(f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]")
        parts.append("[THINK][/THINK]")
        return "".join(parts)
    if model_type in ("bailing_moe_v3_vl", "bailing_hybrid"):
        parts = []
        has_sys = bool(messages) and messages[0].get("role") == "system"
        if not has_sys:
            parts.append("<role>SYSTEM</role>detailed thinking off<|role_end|>")
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system" and idx == 0:
                sys_txt = f"{content}\ndetailed thinking off" if content else "detailed thinking off"
                parts.append(f"<role>SYSTEM</role>{sys_txt}<|role_end|>")
            elif role == "user":
                parts.append(f"<role>HUMAN</role>{content}<|role_end|>")
            elif role == "assistant":
                parts.append(f"<role>ASSISTANT</role>\n<think></think>{content}<|role_end|>")
            elif role == "system":
                parts.append(f"<role>SYSTEM</role>{content}<|role_end|>")
        parts.append("<role>ASSISTANT</role>\n<think></think>")
        return "".join(parts)
    if model_type == "hy_v4_flash":
        hy_start = "<｜hy_start:opensource｜>"
        hy_mid = "<｜hy_middle:opensource｜>"
        hy_end = "<｜hy_end:opensource｜>"
        hy_rm = "<｜reasoning_mode:opensource｜>"
        think_b = "<think:opensource>"
        think_e = "</think:opensource>"
        parts = []
        has_sys = bool(messages) and messages[0].get("role") == "system"
        if not has_sys:
            parts.append(f"{hy_start}system{hy_mid}{hy_rm}reasoning_effort:no_think{hy_end}")
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system" and idx == 0:
                parts.append(f"{hy_start}system{hy_mid}{content}{hy_rm}reasoning_effort:no_think{hy_end}")
            else:
                parts.append(f"{hy_start}{role}{hy_mid}{content}{hy_end}")
        parts.append(f"{hy_start}assistant{hy_mid}{think_b}{think_e}")
        return "".join(parts)
    if model_type == "deepseek_v41":
        parts = ["<｜begin▁of▁sentence｜>"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                parts.append(f"<｜User｜>{content}")
            elif role == "assistant":
                parts.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
            elif role == "system":
                parts.append(f"{content}\n")
        parts.append("<｜Assistant｜></think>")
        return "".join(parts)
    if model_type in ("gemma4", "gemma4_text"):
        parts = ["<bos>"]
        loop_msgs = list(messages)
        if reasoning_effort > 0.0 or (loop_msgs and loop_msgs[0].get("role") in ("system", "developer")):
            parts.append("<|turn>system\n")
            if reasoning_effort > 0.0:
                parts.append("<|think|>\n")
            if loop_msgs and loop_msgs[0].get("role") in ("system", "developer"):
                parts.append(loop_msgs[0].get("content", "").strip())
                loop_msgs = loop_msgs[1:]
            parts.append("<turn|>\n")
        for msg in loop_msgs:
            role = msg.get("role", "user")
            if role == "assistant":
                role = "model"
            content = msg.get("content", "")
            parts.append(f"<|turn>{role}\n{content}<turn|>\n")
        if reasoning_effort > 0.0:
            parts.append("<|turn>model\n")
        else:
            parts.append("<|turn>model\n<|channel>thought\n<channel|>")
        return "".join(parts)
    if model_type in ("glm_loop", "glm-loop", "glm_dsa", "glm-dsa"):
        if reasoning_effort <= 0.35:
            eff_label = "Low"
        elif reasoning_effort <= 0.75:
            eff_label = "High"
        else:
            eff_label = "Max"
        parts = [f"[gMASK]<sop><|system|>Reasoning Effort: {eff_label}"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|system|>{content}")
            elif role == "user":
                parts.append(f"<|user|>{content}")
            elif role == "assistant":
                parts.append(f"<|assistant|><think></think>{content}")
            elif role == "tool":
                parts.append(f"<|observation|>{content}")
        if reasoning_effort <= 0.0:
            parts.append("<|assistant|><think></think>")
        else:
            parts.append("<|assistant|><think>")
        return "".join(parts)
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"


def strip_thinking_trace(raw_text: str) -> str:
    """Extract the final visible answer after `</think>` or `<channel|>` thinking blocks."""
    s = raw_text
    for marker in ("</think>", "<channel|>", "[/THINK]", "</think:opensource>"):
        idx = s.rfind(marker)
        if idx != -1:
            s = s[idx + len(marker) :]
    for tok in ("<|im_end|>", "<turn|>", "<eos>", "<|endoftext|>", "<|end_message|>", "<|eot|>"):
        s = s.replace(tok, "")
    return s.strip()


def _sample_next_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> int:
    logits_f = logits.astype(np.float64)
    if temperature <= 1e-6:
        return int(np.argmax(logits_f))
    scaled = logits_f / temperature
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    if top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, top_p)) + 1
        keep_idx = order[: max(1, cutoff)]
        keep_p = probs[keep_idx]
        keep_p /= np.sum(keep_p)
        r = rng if rng is not None else np.random.default_rng()
        return int(r.choice(keep_idx, p=keep_p))
    r = rng if rng is not None else np.random.default_rng()
    return int(r.choice(len(probs), p=probs))


class SiphonEngine:
    """High-level TorchTPU inference engine supporting all Siphon model families."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        hbm_expert_gb: float = 7.0,
        max_ctx: int = 4096,
        cache_dir: Optional[str | Path] = None,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        device: Optional[torch.device] = None,
    ):
        self.model_dir = Path(model_dir)
        self.max_ctx = max_ctx
        self.device = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        self.model: Any = None
        self.tokenizer: Any = None
        self.eos_ids: set[int] = set()

        # Detect model format: GGUF file/dir, S_K container file, params.json (NemoChonk), or HF config.json
        is_gguf = (self.model_dir.is_file() and self.model_dir.suffix == ".gguf") or (
            self.model_dir.is_dir()
            and not (self.model_dir / "params.json").exists()
            and not bool(list(self.model_dir.glob("*.safetensors")))
            and bool(list(self.model_dir.glob("*.gguf")))
        )
        if is_gguf:
            g_probe = GgufModelReader(self.model_dir, load_tokenizer_meta=True)
            arch = g_probe.arch
            self.model_type = arch
            # Prefer tokenizer.json next to GGUF if present; otherwise build from GGUF metadata
            tok_dir = self.model_dir.parent if self.model_dir.is_file() else self.model_dir
            if (tok_dir / "tokenizer.json").exists():
                self.tokenizer = load_tokenizer(tok_dir)
            else:
                self.tokenizer = build_tokenizer_from_gguf(g_probe)
            eos_meta = g_probe.meta.get("tokenizer.ggml.eos_token_id")
            eot_meta = g_probe.meta.get("tokenizer.ggml.eot_token_id")
            g_probe.close()

            if arch in ("qwen35moe", "qwen3_5_moe"):
                self.model = Qwen36Model.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id}
                for tok in ("<|im_end|>", "<|endoftext|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif arch in ("glimmer", "muse-glimmer", "muse_glimmer"):
                self.model_type = "glimmer"
                self.model = GlimmerModel.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id, self.model.cfg.eot_token_id}
                for tok in ("<|eot|>", "<|end_of_text|>", "<|eom|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif arch in ("qwen4exp", "qwen4_exp", "qwen4_moe"):
                self.model = Qwen4Model.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id}
                for tok in ("<|im_end|>", "<|endoftext|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif arch in ("deepseek41", "deepseek_v41"):
                self.model_type = "deepseek_v41"
                self.model = DeepSeekV41Model.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id}
                for tok in ("<｜end▁of▁sentence｜>", "<|eos|>", "</s>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif arch in ("gemma4", "gemma4_text"):
                self.model_type = "gemma4"
                self.model = Gemma4Model.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id, 1, 106}
                for tok in ("<eos>", "<turn|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif arch in ("glm-loop", "glm_loop", "glm-dsa", "glm_dsa"):
                self.model_type = "glm_loop"
                self.model = GlmLoopModel.from_gguf(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id, 154820, 154827, 154829}
                for tok in ("<|endoftext|>", "<|user|>", "<|observation|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            else:
                raise ValueError(f"Unsupported GGUF architecture '{arch}'")
            if eos_meta is not None:
                self.eos_ids.add(int(eos_meta))
            if eot_meta is not None:
                self.eos_ids.add(int(eot_meta))
            return
        elif self.model_dir.is_file() and SkContainerReader.is_container(self.model_dir):
            s_probe = SkContainerReader(self.model_dir)
            s_arch = s_probe.arch
            tok_json_str = s_probe.manifest.get("tokenizer_json", "")
            s_probe.close()
            if tok_json_str:
                tok = Tokenizer.from_str(tok_json_str)
                if hasattr(tok, "compile") and not hasattr(tok, "encode"):
                    tok = tok.compile()
                self.tokenizer = tok
            else:
                self.tokenizer = load_tokenizer(self.model_dir.parent)
            if "bailing" in s_arch or "ling" in s_arch:
                self.model_type = "bailing_moe_v3_vl"
                self.model = Ling32Model.from_container(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id}
                for tok in ("<|role_end|>", "<|endoftext|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            elif "hy_v4" in s_arch or "hy4" in s_arch:
                self.model_type = "hy_v4_flash"
                self.model = Hy4FlashModel.from_container(
                    self.model_dir,
                    hbm_expert_gb=hbm_expert_gb,
                    cache_dir=cache_dir,
                    use_tpu_sync=use_tpu_sync,
                    enable_shm=enable_shm,
                    device=self.device,
                )
                self.eos_ids = {self.model.cfg.eos_token_id}
                for tok in ("<｜hy_end:opensource｜>", "<|extra_0|>", "<|eos|>", "<|endoftext|>"):
                    tid = self.tokenizer.token_to_id(tok)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            else:
                raise ValueError(f"Unsupported S_K container architecture '{s_arch}'")
            return

        cfg_path = self.model_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
            self.model_type = raw_cfg.get("model_type", "")
        elif (self.model_dir / "params.json").exists():
            self.model_type = "nemochonk"
        else:
            raise FileNotFoundError(f"No config.json or params.json found in {self.model_dir}")

        if self.model_type == "nemochonk" and (self.model_dir / "tekken.json").exists():
            self.tokenizer = TekkenTokenizer(self.model_dir / "tekken.json")
        else:
            self.tokenizer = load_tokenizer(self.model_dir)

        if self.model_type == "nemochonk":
            self.model = NemoChonkModel.from_safetensors(
                self.model_dir,
                hbm_expert_gb=hbm_expert_gb,
                cache_dir=cache_dir,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                device=self.device,
            )
            self.eos_ids = {TekkenTokenizer.ID_EOS}
        elif self.model_type in ("qwen4_moe", "qwen4_exp"):
            self.model = Qwen4Model.from_safetensors(
                self.model_dir,
                hbm_expert_gb=hbm_expert_gb,
                cache_dir=cache_dir,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                device=self.device,
            )
            self.eos_ids = {self.model.cfg.eos_token_id}
            for tok in ("<|im_end|>", "<|endoftext|>"):
                tid = self.tokenizer.token_to_id(tok)
                if tid is not None:
                    self.eos_ids.add(int(tid))
        elif self.model_type == "inkling2_loop":
            self.model = Inkling2Model.from_safetensors(
                self.model_dir,
                hbm_expert_gb=hbm_expert_gb,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                device=self.device,
            )
            self.eos_ids = {self.model.cfg.eos_token_id}
            for tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
                tid = self.tokenizer.token_to_id(tok)
                if tid is not None:
                    self.eos_ids.add(int(tid))
        elif self.model_type in ("gemma4", "gemma4_text"):
            self.model = Gemma4Model.from_pretrained(
                self.model_dir,
                hbm_expert_gb=hbm_expert_gb,
                cache_dir=cache_dir,
                use_tpu_sync=use_tpu_sync,
                enable_shm=enable_shm,
                device=self.device,
            )
            self.eos_ids = {self.model.cfg.eos_token_id, 1, 106}
            for tok in ("<eos>", "<turn|>"):
                tid = self.tokenizer.token_to_id(tok)
                if tid is not None:
                    self.eos_ids.add(int(tid))
        else:
            raise ValueError(f"Unsupported model_type '{self.model_type}'")

    def encode(self, text: str) -> List[int]:
        try:
            enc = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            enc = self.tokenizer.encode(text)
        return list(enc.ids)

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        try:
            return self.tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)
        except TypeError:
            return self.tokenizer.decode(list(token_ids))

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        prefill_chunk: int = 64,
        use_chat_template: bool = True,
        system_prompt: Optional[str] = None,
        reasoning_effort: float = 0.0,
        strip_thinking: bool = False,
        seed: int = 42,
    ) -> Tuple[str, List[int], GenerationStats]:
        if use_chat_template:
            msgs: List[Dict[str, str]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            text_in = format_chat_prompt(self.model_type, msgs, reasoning_effort=reasoning_effort)
        else:
            text_in = prompt
        prompt_ids = self.encode(text_in)
        if not prompt_ids:
            raise ValueError("Prompt tokenized to 0 tokens")

        cache = self.model.create_cache(max_ctx=max(self.max_ctx, len(prompt_ids) + max_new_tokens + 64))
        rng = np.random.default_rng(seed)

        import inspect
        from siphon.kernels import is_fast_mode

        supports_vlen = is_fast_mode() and ("valid_len" in inspect.signature(self.model.forward).parameters)
        m_cfg = getattr(self.model, "cfg", None)
        swa_cap = int(
            getattr(m_cfg, "sliding_window", 0)
            or getattr(m_cfg, "sliding_window_size", 0)
            or getattr(m_cfg, "window", 0)
            or 0
        )

        t_pf0 = time.perf_counter()
        logits = None
        # Static-shape prefill buckets:
        #   - When model supports `valid_len` (fast mode), pad any tail `rem <= 64` to the
        #     smallest bucket in (8, 16, 32, 64) so e.g. a 55-token prompt runs in ONE pass
        #     instead of 5 separate full-model forward passes!
        #   - Otherwise fall back to binary buckets (64, 32, 16, 8, 4, 2, 1).
        pos = 0
        n_prompt = len(prompt_ids)
        while pos < n_prompt:
            rem = n_prompt - pos
            if supports_vlen and 1 < rem <= prefill_chunk and rem <= 64:
                bucket = 64
                for b in (8, 16, 32, 64):
                    if rem <= b and b <= prefill_chunk:
                        bucket = b
                        break
                if swa_cap == 0 or (pos + bucket <= swa_cap):
                    chunk = list(prompt_ids[pos : pos + rem]) + [0] * (bucket - rem)
                    logits = self.model.forward(chunk, cache, return_last_only=True, valid_len=rem)
                    pos += rem
                    continue
            step = 1
            for b in (64, 32, 16, 8, 4, 2, 1):
                if b <= prefill_chunk and b <= rem:
                    step = b
                    break
            chunk = prompt_ids[pos : pos + step]
            logits = self.model.forward(chunk, cache, return_last_only=True)
            pos += step
        sync_device(self.device)
        t_pf = time.perf_counter() - t_pf0

        assert logits is not None
        generated: List[int] = []
        if temperature <= 1e-6:
            next_tok = int(torch.argmax(logits[0]).item())
        else:
            next_tok = _sample_next_token(logits[0].detach().to(torch.float32).cpu().numpy(), temperature, top_p, rng)
        generated.append(next_tok)

        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if next_tok in self.eos_ids:
                break
            logits = self.model.forward([next_tok], cache, return_last_only=True)
            if temperature <= 1e-6:
                next_tok = int(torch.argmax(logits[0]).item())
            else:
                sync_device(self.device)
                next_tok = _sample_next_token(logits[0].detach().to(torch.float32).cpu().numpy(), temperature, top_p, rng)
            generated.append(next_tok)
            if next_tok in self.eos_ids:
                break
        sync_device(self.device)
        t_dec = time.perf_counter() - t_dec0

        out_ids = [t for t in generated if t not in self.eos_ids]
        if strip_thinking:
            out_text = strip_thinking_trace(self.decode(out_ids, skip_special_tokens=False))
        else:
            out_text = self.decode(out_ids)
        telemetry_str = self.model.expert_pool.telemetry.summary()
        mxfp8_pool = getattr(self.model, "mxfp8_pool", None)
        if mxfp8_pool is not None:
            telemetry_str = f"nvfp4[{telemetry_str}] | mxfp8[{mxfp8_pool.telemetry.summary()}]"
        stats = GenerationStats(
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated),
            prefill_s=t_pf,
            decode_s=t_dec,
            expert_telemetry=telemetry_str,
            backend=self.model.expert_pool.backend_name,
        )
        return out_text, generated, stats

    def reset_telemetry(self) -> None:
        self.model.expert_pool.reset_telemetry()
        mxfp8_pool = getattr(self.model, "mxfp8_pool", None)
        if mxfp8_pool is not None:
            mxfp8_pool.reset_telemetry()

    def close(self) -> None:
        self.model.expert_pool.close()
        mxfp8_pool = getattr(self.model, "mxfp8_pool", None)
        if mxfp8_pool is not None:
            mxfp8_pool.close()
        ple = getattr(self.model, "ple_table", None)
        if ple is not None:
            ple.close()
