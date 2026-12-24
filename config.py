"""Configuration loaded from environment / .env with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    bot_token: str
    model_path: Path
    activation_words_file: Path
    personalities_file: Path
    system_prompt_file: Path
    state_file: Path
    context_messages: int
    max_new_tokens: int
    temperature: float
    n_threads: int
    n_ctx: int
    n_gpu_layers: int
    match_mode: str
    reply_to_mention: bool
    change_admin_only: bool
    allowed_chat_ids: frozenset[int]
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    disable_local_model: bool = False
    magic_model_path: Path = BASE_DIR / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        def path(key: str, default: str) -> Path:
            raw = Path(os.getenv(key, default))
            return raw if raw.is_absolute() else BASE_DIR / raw

        raw_ids = os.getenv("ALLOWED_CHAT_IDS", "").strip()
        allowed = frozenset(int(x.strip()) for x in raw_ids.split(",") if x.strip())

        return cls(
            bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            model_path=path("MODEL_PATH", "models/SmolLM2-360M-Instruct-Q4_K_M.gguf"),
            activation_words_file=path("ACTIVATION_WORDS_FILE", "activation_words.txt"),
            personalities_file=path("PERSONALITIES_FILE", "personalities.txt"),
            system_prompt_file=path("SYSTEM_PROMPT_FILE", "system_prompt.txt"),
            state_file=path("STATE_FILE", "state.json"),
            context_messages=_int("CONTEXT_MESSAGES", 8),
            max_new_tokens=_int("MAX_NEW_TOKENS", 160),
            temperature=_float("TEMPERATURE", 0.7),
            n_threads=_int("N_THREADS", 0),
            n_ctx=_int("N_CTX", 2048),
            n_gpu_layers=_int("N_GPU_LAYERS", 0),
            match_mode=os.getenv("MATCH_MODE", "start").strip().lower(),
            reply_to_mention=_bool("REPLY_TO_MENTION", True),
            change_admin_only=_bool("CHANGE_ADMIN_ONLY", False),
            allowed_chat_ids=allowed,
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b",
            disable_local_model=_bool("DISABLE_LOCAL_MODEL", False),
            magic_model_path=path("MAGIC_MODEL_PATH", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
            cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
        )
