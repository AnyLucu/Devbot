"""Local GGUF inference (llama.cpp), response cleanup, and prompt construction."""

from __future__ import annotations

import base64
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from activation import ActivationRule

log = logging.getLogger(__name__)

MIN_PARAMS = 100_000_000
MAX_PARAMS = 400_000_000
MAX_CONTEXT_CHARS = 600

_CONTROL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_EMOJI_RUN = re.compile(r"([^\w\s.,!?;:'\"()\-~]{1,3})\1{3,}")
_PREFIX_STRIP = re.compile(
    r"^\s*(?:assistant|bot|ai|system|reply|response)\s*:\s*",
    re.IGNORECASE,
)


class Backend(Protocol):
    def generate(self, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> str: ...


def make_image_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" or "assistant"
    text: str


def clean_response(text: str, *, personality_name: str = "") -> str:
    """Clean thinking tags, control tokens, role prefixes, outer quotes, and emoji loops."""
    out = _THINK_BLOCK.sub("", text).strip()
    for token in _CONTROL_TOKENS:
        out = out.replace(token, "")
    out = out.strip()

    # Strip leaked labels like "Assistant:" or "Nezuko:" at the start.
    out = _PREFIX_STRIP.sub("", out).strip()
    if personality_name:
        name_re = re.compile(
            r"^\s*" + re.escape(personality_name) + r"\s*:\s*", re.IGNORECASE
        )
        out = name_re.sub("", out).strip()

    # Unwrap matching outer straight/curly quotes left by small models.
    if len(out) >= 2 and (
        (out[0] == '"' and out[-1] == '"')
        or (out[0] == "“" and out[-1] == "”")
    ):
        inner = out[1:-1].strip()
        if inner:
            out = inner

    # Collapse runaway repeated symbols/emojis (e.g. 😂😂😂😂😂 -> 😂😂).
    out = _EMOJI_RUN.sub(lambda m: m.group(1) * 2, out)

    # Deduplicate consecutive identical non-empty lines.
    deduped: list[str] = []
    for line in out.splitlines():
        if not deduped or line.strip().casefold() != deduped[-1].strip().casefold() or not line.strip():
            deduped.append(line)
    out = "\n".join(deduped).strip()
    return out


def build_system_prompt(
    *,
    global_prompt: str,
    personality: str,
    personality_name: str,
    rule: ActivationRule | None,
) -> str:
    parts = [
        global_prompt.strip(),
        f"YOUR NAME IS {personality_name}. STAY IN CHARACTER:\n{personality.strip()}",
    ]
    if rule is not None:
        parts.append(
            f"ACTIVE RESPONSE MODE: {rule.word}\n"
            f"RESPONSE GUIDANCE: {rule.guidance}\n"
            "Follow this guidance carefully while staying in the chosen personality."
        )
    return "\n\n".join(p for p in parts if p)


def build_messages(
    *,
    system_prompt: str,
    history: Iterable[ChatTurn],
    user_text: str,
    rule: ActivationRule | None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn.role, "content": turn.text[:MAX_CONTEXT_CHARS]})

    if not user_text.strip():
        if rule is not None:
            user_text = (
                f"Apply the '{rule.word}' response mode to the recent group discussion. "
                "If there is no discussion to work with, briefly explain what this mode "
                "does and give 2-3 short example prompts the group can send."
            )
        else:
            user_text = "hi"
    messages.append({"role": "user", "content": user_text})
    return messages


class LlamaBackend:
    """Thread-safe local GGUF inference via llama.cpp."""

    def __init__(
        self,
        model_path: Path,
        *,
        n_ctx: int = 2048,
        n_threads: int = 0,
        n_gpu_layers: int = 0,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python download_model.py"
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is required for local inference. "
                "Install it with: pip install -r requirements.txt"
            ) from exc

        threads = n_threads or max(1, (os.cpu_count() or 2) // 2)
        log.info("Loading model %s (n_ctx=%s, n_threads=%s)", model_path, n_ctx, threads)
        self._lock = threading.Lock()
        self.last_usage: dict[str, Any] = {}
        self._llama = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        params = self._param_count()
        if params:
            log.info("Model parameters: %s", f"{params:,}")
            if not (MIN_PARAMS <= params <= MAX_PARAMS):
                log.info(
                    "Model has %s parameters (larger models usually give better Hinglish & persona).",
                    f"{params:,}",
                )

    def _param_count(self) -> int | None:
        try:
            import llama_cpp

            return int(llama_cpp.llama_model_n_params(self._llama.model))
        except Exception:  # pragma: no cover - version dependent
            return None

    def generate(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
        t0 = time.monotonic()
        with self._lock:
            self._llama.reset()
            result = self._llama.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.92,
                min_p=0.05,
                repeat_penalty=1.18,
                frequency_penalty=0.4,
                presence_penalty=0.4,
                seed=random.randint(0, 2**31 - 1),
                stop=list(_CONTROL_TOKENS),
            )
        latency_ms = int((time.monotonic() - t0) * 1000)
        usage = result.get("usage") or {}
        choices = result.get("choices") or []
        text = str(choices[0].get("message", {}).get("content", "")).strip() if choices else ""
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens))
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
        }
        return text


def _strip_image_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            cleaned.append({**msg, "content": "\n".join(p for p in text_parts if p).strip()})
        else:
            cleaned.append(msg)
    return cleaned


class GroqBackend:
    """Groq OpenAI-compatible chat completions backend (e.g. qwen/qwen3.8-27b)."""

    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
    FALLBACK_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
    supports_vision = True

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "qwen/qwen3.8-27b",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for GroqBackend")
        self._api_key = api_key
        self.model = model
        self._timeout = timeout
        self.last_usage: dict[str, Any] = {}

    def generate(self, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> str:
        import httpx

        candidates = [self.model] + [m for m in self.FALLBACK_MODELS if m != self.model]
        last_error: RuntimeError | None = None
        for idx, model in enumerate(candidates):
            payload_messages = messages if idx == 0 else _strip_image_blocks(messages)
            t0 = time.monotonic()
            body: dict[str, Any] = {
                "model": model,
                "messages": payload_messages,
                "max_tokens": max(max_tokens, 512) if model.startswith("openai/gpt-oss") else max_tokens,
                "temperature": temperature,
                "top_p": 0.92,
                "presence_penalty": 0.3,
                "frequency_penalty": 0.3,
            }
            if model.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "low"
            response = httpx.post(
                self.ENDPOINT,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=self._timeout,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            if response.status_code == 429:
                last_error = RuntimeError(
                    f"Groq API error 429 for {model}: {response.text[:240]}"
                )
                if idx + 1 < len(candidates):
                    log.warning("Groq 429 on %s; trying fallback model %s", model, candidates[idx + 1])
                    continue
                raise last_error
            if response.status_code >= 400:
                raise RuntimeError(
                    f"Groq API error {response.status_code} for {model}: {response.text[:240]}"
                )
            data = response.json()
            usage = data.get("usage") or {}
            headers = response.headers
            self.last_usage = {
                "model": model,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
                "latency_ms": latency_ms,
                "remaining_requests": headers.get("x-ratelimit-remaining-requests", ""),
                "limit_requests": headers.get("x-ratelimit-limit-requests", ""),
                "remaining_tokens": headers.get("x-ratelimit-remaining-tokens", ""),
                "limit_tokens": headers.get("x-ratelimit-limit-tokens", ""),
            }
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str(choices[0].get("message", {}).get("content", "")).strip()
        assert last_error is not None
        raise last_error


class EchoBackend:
    """Offline backend for testing prompt assembly without loading a model."""

    def generate(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        return f"[dry-run] system={len(system)} chars; user={user[:120]}"
