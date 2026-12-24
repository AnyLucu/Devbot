"""Cute Telegram chatbot with group mention activation, personalities, and persistent memory."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, MessageEntityType
from telegram.error import BadRequest, Forbidden
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from activation import ActivationRule, load_activation_words, match_activation
from config import Settings
from image_gen import generate_image
from llm import (
    MAX_CONTEXT_CHARS,
    Backend,
    ChatTurn,
    EchoBackend,
    GroqBackend,
    LlamaBackend,
    build_messages,
    build_system_prompt,
    clean_response,
    make_image_data_url,
)
from personalities import PersonalityStore, load_personalities

log = logging.getLogger(__name__)

MAX_REPLY_CHARS = 3800
MAX_GENERATION_ATTEMPTS = 3
MAX_STICKER_BYTES = 5 * 1024 * 1024
AMBIENT_GROUP_LINES = 6
TYPING_REFRESH_SECONDS = 4.0
ANONYMOUS_ADMIN_ID = 1087968824
RELOAD_ALLOWED_USERNAMES = frozenset({"anylucu_alt"})
TME_LINK_RE = re.compile(
    r"^(?:https?://)?(?:t\.me|telegram\.me)/(?:c/(\d+)|([A-Za-z0-9_]+))/(\d+)(?:\?.*)?$"
)
MARKINIM_BOT_USERNAME = "markinimbot"
MARKINIM_TRIGGER_RE = re.compile(r"(?<!\w)#(?:fce|adb)(?!\w)", re.IGNORECASE)
STARTUP_MESSAGE = "Hii cuties! I'm awake and turned on now~"
SHUTDOWN_MESSAGE = "Going to sleep now, bye-bye cuties! I'll be back soon~"

MARKINIM_REPLIES: dict[str, str] = {
    "nezuko": "Arre bhai tum iska kya karoge, bar bar mangte rehte ho~ 😂🌸",
    "developer nezuko": "Arre bhai phir se #fce/#adb? Local cache kar lo na yaar, bar bar mangte ho~ 😂💻",
    "grumpy senior": "Arre bhai phir se #fce/#adb? Bookmark kar lo yaar.",
    "mentor": "Arre bhai bar bar kyun mangte ho? Save karke rakh lo na~ 😊",
    "sre": "Arre bhai iska SLO tod doge, bar bar mangte ho 😂",
    "code reviewer": "[nit] Phir se wahi request? Arre bhai iska kya karoge~",
    "security auditor": "Arre bhai suspicious lag raha hai, bar bar kyun mangte ho? 🤔",
}
DEFAULT_MARKINIM_REPLY = "Arre bhai tum iska kya karoge, bar bar mangte rehte ho~ 😂"

REMOVED_USER_REPLIES: dict[str, str] = {
    "nezuko": "Arre yaar, iss bichare ne kya kar diya? 🥺🌸",
    "developer nezuko": "Arre yaar, iss bichare ne kya kar diya? Commit log check karo 🥺💻",
    "grumpy senior": "Hmph, iss bichare ne kya kar diya ab?",
    "mentor": "Arey, iss bichare ne kya kar diya? Sab theek toh hai? 🥺",
    "sre": "Incident alert: iss bichare ne kya kar diya? 😅",
    "code reviewer": "Wait—iss bichare ne kya kar diya? Reason missing in log.",
    "security auditor": "Audit check: iss bichare ne kya kar diya? 👀",
}
DEFAULT_REMOVED_USER_REPLY = "Arre, iss bichare ne kya kar diya? 🥺"


def _personality_reply(personality_name: str, mapping: dict[str, str], default: str) -> str:
    return mapping.get(personality_name.strip().casefold(), default)

# Generic dev-command words that should only trigger at the start of a group message.
START_ONLY_WORDS = frozenset({
    "help", "explain", "review", "debug", "optimize", "test",
    "refactor", "architecture", "sql", "git", "docker", "summarize",
})

# Words that trigger loading knowledge.txt into the prompt.
DEV_KNOWLEDGE_HINT_WORDS = frozenset({
    "tornado", "air", "mt6835", "dimensity", "dimensity 6300", "dimensity 6100",
    "redmi 15c", "poco c85", "redmi 15r", "redmi 17c",
    "redmi 13c", "redmi 13r", "poco m6",
    "kernel", "kernelsu", "ksu", "susfs", "magisk",
    "init_boot", "vendor_boot", "vbmeta", "dtbo", "dtb", "anykernel", "fastboot",
    "bootloop", "twrp", "orangefox", "hyperos", "bootloader", "mtkclient", "kmi",
    "payload", "gsi", "lineage", "aosp", "logcat", "dmesg", "compile", "rom",
    "recovery", "root", "brick", "flash", "firmware", "ota", "android",
})

# Default knowledge file per group chat ID.
CHAT_KNOWLEDGE_FILES: dict[int, str] = {
    -1003969681826: "knowledge.txt",      # tornado (Redmi 15C 5G / POCO C85 5G)
    -1003873616040: "knowledge_air.txt",  # air (Redmi 13C 5G / POCO M6 5G)
}
_AIR_HINT_WORDS = ("air", "redmi 13c", "redmi 13r", "poco m6", "6100")
_TORNADO_HINT_WORDS = ("tornado", "redmi 15c", "redmi 15r", "redmi 17c", "poco c85", "6300")

BOT_COMMANDS = [
    BotCommand("start", "Say hi to me"),
    BotCommand("img", "Generate an image fast"),
    BotCommand("reply", "Reply to a message"),
    BotCommand("change", "Switch personality"),
    BotCommand("qwen", "Switch to Groq Qwen model"),
    BotCommand("local", "Switch back to local model"),
    BotCommand("usage", "Show API / local usage stats"),
    BotCommand("words", "List group activation words"),
    BotCommand("reset", "Clear chat memory"),
    BotCommand("status", "Show bot status & settings"),
    BotCommand("reload", "Reload prompts, words & knowledge (admins)"),
    BotCommand("help", "Show help"),
]


def _is_too_similar(candidate: str, recent_replies: list[str]) -> bool:
    norm = " ".join(candidate.lower().split())
    if not norm:
        return True
    words = set(norm.split())
    for prev in recent_replies:
        prev_norm = " ".join(prev.lower().split())
        if not prev_norm:
            continue
        if norm == prev_norm:
            return True
        if SequenceMatcher(None, norm, prev_norm).ratio() >= 0.72:
            return True
        prev_words = set(prev_norm.split())
        if words and prev_words and len(words) >= 5 and len(prev_words) >= 5:
            overlap = len(words & prev_words) / max(len(words), len(prev_words))
            if overlap >= 0.75:
                return True
    return False


def _atomic_write_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_known_chats(chats_file: Path, allowed_chat_ids: frozenset[int]) -> set[int]:
    chats: set[int] = set(allowed_chat_ids)
    if chats_file.exists():
        try:
            data = json.loads(chats_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = []
        if isinstance(data, list):
            for item in data:
                try:
                    chats.add(int(item))
                except (TypeError, ValueError):
                    continue
    return chats


def _load_history(history_file: Path, maxlen: int) -> dict[int, deque[ChatTurn]]:
    result: dict[int, deque[ChatTurn]] = {}
    if not history_file.exists():
        return result
    try:
        data = json.loads(history_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return result
    if not isinstance(data, dict):
        return result
    for key, turns in data.items():
        try:
            chat_id = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(turns, list):
            continue
        dq: deque[ChatTurn] = deque(maxlen=maxlen)
        for item in turns:
            if (
                isinstance(item, dict)
                and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("text"), str)
            ):
                dq.append(ChatTurn(item["role"], item["text"][:MAX_CONTEXT_CHARS]))
        if dq:
            result[chat_id] = dq
    return result


def _load_chat_backends(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    if not path.exists():
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return result
    if isinstance(data, dict):
        for key, value in data.items():
            try:
                chat_id = int(key)
            except (TypeError, ValueError):
                continue
            if value in {"local", "qwen", "magic"}:
                result[chat_id] = value
    return result


def _load_optional_text(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _load_optional_rules(path: Path) -> list[ActivationRule]:
    if not path.is_file():
        return []
    return load_activation_words(path)


def _match_group_rule(
    text: str,
    rules: list[ActivationRule],
    *,
    bot_username: str | None = None,
) -> ActivationRule | None:
    """Match specific device/kernel rules anywhere, and generic dev words at start."""
    anywhere_rules = [r for r in rules if r.word not in START_ONLY_WORDS]
    start_rules = [r for r in rules if r.word in START_ONLY_WORDS]
    m = match_activation(text, anywhere_rules, mode="anywhere", bot_username=bot_username)
    if m is not None:
        return m.rule
    m = match_activation(text, start_rules, mode="start", bot_username=bot_username)
    if m is not None:
        return m.rule
    return None


def _needs_knowledge(text: str, rule: ActivationRule | None) -> bool:
    if rule is not None and rule.word in DEV_KNOWLEDGE_HINT_WORDS:
        return True
    lower = text.lower()
    for word in DEV_KNOWLEDGE_HINT_WORDS:
        if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", lower):
            return True
    return False


def _default_usage() -> dict:
    return {
        "qwen": {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "last_latency_ms": 0,
            "errors": 0,
            "fallbacks": 0,
            "remaining_requests": "",
            "limit_requests": "",
            "remaining_tokens": "",
            "limit_tokens": "",
        },
        "local": {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "last_latency_ms": 0,
            "total_latency_ms": 0,
        },
        "magic": {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "last_latency_ms": 0,
            "total_latency_ms": 0,
        },
    }


def _load_usage(path: Path) -> dict:
    base = _default_usage()
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return base
    if isinstance(data, dict):
        for bucket in ("qwen", "local", "magic"):
            src = data.get(bucket)
            if isinstance(src, dict):
                for key, default_val in base[bucket].items():
                    val = src.get(key, default_val)
                    if isinstance(default_val, int):
                        try:
                            base[bucket][key] = int(val)
                        except (TypeError, ValueError):
                            pass
                    elif isinstance(val, str):
                        base[bucket][key] = val
    return base


def _format_usage(usage: dict, active_name: str, groq_model: str, local_model: str) -> str:
    q = usage["qwen"]
    loc = usage["local"]
    lines = [f"Usage Stats (active: {active_name})"]
    q_line = (
        f"Groq ({groq_model}): {q['requests']} reqs | "
        f"{q['total_tokens']:,} tokens ({q['prompt_tokens']:,} in / {q['completion_tokens']:,} out)"
    )
    if q["last_latency_ms"]:
        q_line += f" | last {q['last_latency_ms']}ms"
    lines.append(q_line)
    rl_parts = []
    if q["remaining_requests"]:
        lim = f"/{q['limit_requests']}" if q["limit_requests"] else ""
        rl_parts.append(f"reqs left {q['remaining_requests']}{lim}")
    if q["remaining_tokens"]:
        lim = f"/{q['limit_tokens']}" if q["limit_tokens"] else ""
        rl_parts.append(f"tokens left {q['remaining_tokens']}{lim}")
    if rl_parts:
        lines.append("Rate limit: " + " | ".join(rl_parts))
    if q["errors"] or q["fallbacks"]:
        lines.append(f"Groq errors: {q['errors']} | fallbacks to local: {q['fallbacks']}")

    l_avg = int(loc["total_latency_ms"] / loc["requests"]) if loc["requests"] else 0
    l_line = (
        f"Local ({local_model}): {loc['requests']} reqs | "
        f"{loc['total_tokens']:,} tokens ({loc['prompt_tokens']:,} in / {loc['completion_tokens']:,} out)"
    )
    if loc["last_latency_ms"]:
        l_line += f" | last {loc['last_latency_ms']}ms (avg {l_avg}ms)"
    lines.append(l_line)

    mg = usage.get("magic") or {}
    if mg.get("requests"):
        m_avg = int(mg["total_latency_ms"] / mg["requests"])
        lines.append(
            f"Magic (Qwen2.5-1.5B): {mg['requests']} reqs | "
            f"{mg['total_tokens']:,} tokens | last {mg['last_latency_ms']}ms (avg {m_avg}ms)"
        )
    return "\n".join(lines)


@dataclass
class BotState:
    settings: Settings
    store: PersonalityStore
    system_prompt: str
    rules: list[ActivationRule]
    knowledge: str
    knowledge_file: Path
    knowledge_by_name: dict[str, str]
    backend: Backend | None
    history: dict[int, deque[ChatTurn]]
    chats_file: Path
    history_file: Path
    backends_file: Path
    usage_file: Path
    usage: dict = field(default_factory=_default_usage)
    groq_backend: Backend | None = None
    magic_backend: Backend | None = None
    chat_backends: dict[int, str] = field(default_factory=dict)
    known_chats: set[int] = field(default_factory=set)
    ambient: dict[int, deque[str]] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)

    @classmethod
    def load(cls, settings: Settings, dry_run: bool = False) -> "BotState":
        store = PersonalityStore(
            load_personalities(settings.personalities_file), settings.state_file
        )
        system_prompt = settings.system_prompt_file.read_text(encoding="utf-8").strip()
        rules = _load_optional_rules(settings.activation_words_file)
        knowledge_file = settings.activation_words_file.with_name("knowledge.txt")
        knowledge_by_name = {
            "knowledge.txt": _load_optional_text(knowledge_file),
            "knowledge_air.txt": _load_optional_text(
                settings.activation_words_file.with_name("knowledge_air.txt")
            ),
        }
        knowledge = knowledge_by_name["knowledge.txt"]
        groq_backend: Backend | None = (
            GroqBackend(settings.groq_api_key, model=settings.groq_model)
            if settings.groq_api_key and not dry_run
            else None
        )
        backend: Backend | None
        if dry_run:
            backend = EchoBackend()
        elif settings.disable_local_model:
            log.info("DISABLE_LOCAL_MODEL=true; skipping local GGUF model load.")
            backend = None
        else:
            try:
                backend = LlamaBackend(
                    settings.model_path,
                    n_ctx=settings.n_ctx,
                    n_threads=settings.n_threads,
                    n_gpu_layers=settings.n_gpu_layers,
                )
            except (FileNotFoundError, RuntimeError) as exc:
                if groq_backend is None:
                    raise
                log.warning("Local model unavailable (%s); running on Groq only.", exc)
                backend = None
        if backend is None and groq_backend is None:
            raise RuntimeError("No backend available. Set GROQ_API_KEY or install the local model.")

        chats_file = settings.state_file.with_name("chats.json")
        history_file = settings.state_file.with_name("history.json")
        backends_file = settings.state_file.with_name("backends.json")
        usage_file = settings.state_file.with_name("usage.json")
        return cls(
            settings=settings,
            store=store,
            system_prompt=system_prompt,
            rules=rules,
            knowledge=knowledge,
            knowledge_file=knowledge_file,
            knowledge_by_name=knowledge_by_name,
            backend=backend,
            history=_load_history(history_file, settings.context_messages),
            chats_file=chats_file,
            history_file=history_file,
            backends_file=backends_file,
            usage_file=usage_file,
            usage=_load_usage(usage_file),
            groq_backend=groq_backend,
            chat_backends=_load_chat_backends(backends_file),
            known_chats=_load_known_chats(chats_file, settings.allowed_chat_ids),
        )

    def ensure_magic_backend(self) -> Backend:
        if self.magic_backend is None:
            self.magic_backend = LlamaBackend(
                self.settings.magic_model_path,
                n_ctx=self.settings.n_ctx,
                n_threads=self.settings.n_threads,
                n_gpu_layers=self.settings.n_gpu_layers,
            )
        return self.magic_backend

    def active_backend_name(self, chat_id: int) -> str:
        # Start on Qwen whenever Groq is configured; fall back to local if unavailable.
        default_choice = "qwen" if self.groq_backend is not None else "local"
        choice = self.chat_backends.get(chat_id, default_choice)
        if choice == "magic" and (self.magic_backend is not None or self.settings.magic_model_path.is_file()):
            return "magic"
        if choice == "qwen" and self.groq_backend is not None:
            return "qwen"
        if self.backend is not None:
            return "local"
        return "qwen"

    def active_backend(self, chat_id: int) -> Backend:
        active = self.active_backend_name(chat_id)
        if active == "magic":
            return self.ensure_magic_backend()
        if active == "qwen" and self.groq_backend is not None:
            return self.groq_backend
        if self.backend is not None:
            return self.backend
        assert self.groq_backend is not None
        return self.groq_backend

    def set_backend(self, chat_id: int, name: str) -> None:
        if name not in {"local", "qwen", "magic"}:
            raise ValueError(f"Unknown backend {name!r}")
        self.chat_backends[chat_id] = name
        try:
            _atomic_write_json(
                self.backends_file,
                {str(k): v for k, v in self.chat_backends.items()},
            )
        except OSError:
            log.warning("Could not save chat backends to %s", self.backends_file)

    def save_usage(self) -> None:
        try:
            _atomic_write_json(self.usage_file, self.usage)
        except OSError:
            log.warning("Could not save usage stats to %s", self.usage_file)

    def record_usage(self, backend_name: str, backend: Backend, *, answer: str = "", fallback: bool = False) -> None:
        bucket = self.usage[backend_name]
        stats = getattr(backend, "last_usage", None) or {}
        prompt_tokens = int(stats.get("prompt_tokens", 0) or 0)
        completion_tokens = int(stats.get("completion_tokens", 0) or 0)
        if not completion_tokens and answer:
            completion_tokens = max(1, len(answer) // 4)
        total_tokens = int(stats.get("total_tokens", 0) or (prompt_tokens + completion_tokens))
        latency_ms = int(stats.get("latency_ms", 0) or 0)
        bucket["requests"] += 1
        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens
        bucket["total_tokens"] += total_tokens
        bucket["last_latency_ms"] = latency_ms
        if backend_name in {"local", "magic"}:
            bucket["total_latency_ms"] += latency_ms
        else:
            for key in ("remaining_requests", "limit_requests", "remaining_tokens", "limit_tokens"):
                if stats.get(key):
                    bucket[key] = str(stats[key])
        if fallback:
            self.usage["qwen"]["fallbacks"] += 1
        self.save_usage()

    def record_qwen_error(self, *, fell_back: bool) -> None:
        self.usage["qwen"]["errors"] += 1
        if fell_back:
            self.usage["qwen"]["fallbacks"] += 1
        self.save_usage()

    def _save_known_chats(self) -> None:
        _atomic_write_json(self.chats_file, sorted(self.known_chats))

    def save_history(self) -> None:
        payload = {
            str(chat_id): [{"role": t.role, "text": t.text} for t in turns]
            for chat_id, turns in self.history.items()
            if turns
        }
        try:
            _atomic_write_json(self.history_file, payload)
        except OSError:
            log.warning("Could not save chat history to %s", self.history_file)

    def record_chat(self, chat_id: int) -> None:
        if chat_id not in self.known_chats:
            self.known_chats.add(chat_id)
            try:
                self._save_known_chats()
            except OSError:
                log.warning("Could not save known chats to %s", self.chats_file)

    def remove_chat(self, chat_id: int) -> None:
        changed = False
        if chat_id in self.known_chats:
            self.known_chats.discard(chat_id)
            changed = True
        if changed:
            try:
                self._save_known_chats()
            except OSError:
                log.warning("Could not save known chats to %s", self.chats_file)

    def record_ambient(self, chat_id: int, line: str) -> None:
        if line:
            dq = self.ambient.setdefault(chat_id, deque(maxlen=AMBIENT_GROUP_LINES))
            dq.append(line[:200])

    def reload_files(self) -> None:
        personalities = load_personalities(self.settings.personalities_file)
        system_prompt = self.settings.system_prompt_file.read_text(encoding="utf-8").strip()
        rules = _load_optional_rules(self.settings.activation_words_file)
        base_dir = self.settings.activation_words_file.parent
        knowledge_by_name = {
            "knowledge.txt": _load_optional_text(base_dir / "knowledge.txt"),
            "knowledge_air.txt": _load_optional_text(base_dir / "knowledge_air.txt"),
        }
        self.store.reload(personalities)
        self.system_prompt = system_prompt
        self.rules = rules
        self.knowledge_by_name = knowledge_by_name
        self.knowledge = knowledge_by_name["knowledge.txt"]

    def knowledge_for(self, chat_id: int, text: str) -> str:
        """Select tornado and/or air knowledge based on chat ID and mentioned device."""
        lower = text.lower()
        wants_air = any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", lower) for w in _AIR_HINT_WORDS)
        wants_tornado = any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", lower) for w in _TORNADO_HINT_WORDS)
        default_file = CHAT_KNOWLEDGE_FILES.get(chat_id, "knowledge.txt")

        selected: list[str] = []
        if wants_air and wants_tornado:
            order = ["knowledge.txt", "knowledge_air.txt"]
        elif wants_air:
            order = ["knowledge_air.txt"]
        elif wants_tornado:
            order = ["knowledge.txt"]
        else:
            order = [default_file]
        for fname in order:
            chunk = self.knowledge_by_name.get(fname, "")
            if chunk:
                selected.append(chunk)
        return "\n\n".join(selected)

    def get_history(self, chat_id: int) -> deque[ChatTurn]:
        return self.history.setdefault(chat_id, deque(maxlen=self.settings.context_messages))

    def clear_history(self, chat_id: int) -> None:
        self.history.pop(chat_id, None)
        self.ambient.pop(chat_id, None)
        self.save_history()


def state_of(context: ContextTypes.DEFAULT_TYPE) -> BotState:
    return context.application.bot_data["state"]


def allowed(update: Update, state: BotState) -> bool:
    if not state.settings.allowed_chat_ids:
        return True
    chat = update.effective_chat
    return bool(chat and chat.id in state.settings.allowed_chat_ids)


def _sender_name(user, fallback: str = "someone") -> str:
    if user is None:
        return fallback
    name = (getattr(user, "first_name", None) or getattr(user, "username", None) or "").strip()
    return name or fallback


async def is_admin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    chat = update.effective_chat
    user = update.effective_user
    msg = update.effective_message
    if not chat or not user:
        return False
    if not chat.type.endswith("group"):
        return True
    sender_chat = getattr(msg, "sender_chat", None)
    if sender_chat is not None and sender_chat.id == chat.id:
        return True
    if user.id == ANONYMOUS_ADMIN_ID:
        return True
    try:
        member = await context.bot.get_chat_member(chat.id, user.id)
        return member.status in {"creator", "administrator"}
    except Exception:
        log.warning("Could not check admin status for %s in %s", user.id, chat.id)
        return False


def split_message(text: str, limit: int = MAX_REPLY_CHARS) -> list[str]:
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks


async def send_reply(reply_to: Update, text: str) -> None:
    msg = reply_to.effective_message
    chat = reply_to.effective_chat
    assert msg is not None
    chunks = split_message(text)
    for i, chunk in enumerate(chunks):
        try:
            await msg.reply_text(chunk)
        except BadRequest:
            # Original message may have been deleted while generating a reply.
            bot = msg.get_bot()
            if chat is not None and i == 0:
                await bot.send_message(chat_id=chat.id, text=chunk)
            else:
                raise


@contextlib.asynccontextmanager
async def _keep_typing(bot, chat_id: int):
    stop_event = asyncio.Event()
    try:
        await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    except Exception:
        yield
        return

    async def _loop() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=TYPING_REFRESH_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except Exception:
                return

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        stop_event.set()
        await asyncio.gather(task, return_exceptions=True)


def _strip_mention(text: str, bot_username: str | None) -> str:
    if not bot_username:
        return text.strip()
    cleaned = re.sub(
        r"(?<!\w)@" + re.escape(bot_username) + r"(?!\w)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" ,:;-\t\r\n")


def _is_group_addressed(message, bot, trigger_words: tuple[str, ...] = ()) -> bool:
    text = message.text or ""
    username = getattr(bot, "username", None)
    bot_id = getattr(bot, "id", None)
    if username and re.search(
        r"(?<!\w)@" + re.escape(username) + r"(?!\w)", text, re.IGNORECASE
    ):
        return True
    for word in trigger_words:
        cleaned_word = word.strip()
        if cleaned_word and re.search(
            r"(?<!\w)" + re.escape(cleaned_word) + r"(?!\w)", text, re.IGNORECASE
        ):
            return True
    for entity in getattr(message, "entities", None) or ():
        if entity.type == MessageEntityType.MENTION and username:
            mention = text[entity.offset:entity.offset + entity.length]
            if mention.lstrip("@").casefold() == username.casefold():
                return True
        elif entity.type == MessageEntityType.TEXT_MENTION:
            ent_user = getattr(entity, "user", None)
            if ent_user is not None and bot_id is not None and ent_user.id == bot_id:
                return True
    reply = getattr(message, "reply_to_message", None)
    reply_user = getattr(reply, "from_user", None)
    return bool(reply_user is not None and bot_id is not None and reply_user.id == bot_id)


def _build_group_user_text(
    message,
    sender,
    cleaned_text: str,
    bot_id: int | None,
    ambient_lines: list[str],
) -> str:
    """Include sender name, replied-to message context, and recent group chatter."""
    parts: list[str] = []
    if ambient_lines:
        parts.append("Recent group chat:\n" + "\n".join(ambient_lines[-4:]))

    reply = getattr(message, "reply_to_message", None)
    reply_text = (getattr(reply, "text", None) or getattr(reply, "caption", None) or "").strip()
    reply_user = getattr(reply, "from_user", None)
    if reply_text and (reply_user is None or bot_id is None or reply_user.id != bot_id):
        parts.append(f"Replying to {_sender_name(reply_user)}: {reply_text[:200]}")

    speaker = _sender_name(sender, fallback="")
    msg_line = f"{speaker}: {cleaned_text}" if speaker else cleaned_text
    if parts:
        parts.append(msg_line)
        return "\n".join(parts)
    return msg_line


def _format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


async def _broadcast(app: Application, text: str) -> None:
    state: BotState = app.bot_data["state"]
    for chat_id in list(state.known_chats):
        try:
            await app.bot.send_message(chat_id=chat_id, text=text)
        except Forbidden:
            log.info("Removed chat %s (bot cannot send messages there)", chat_id)
            state.remove_chat(chat_id)
        except Exception as exc:
            log.warning("Could not send status message to chat %s: %s", chat_id, exc)


async def on_startup(app: Application) -> None:
    state: BotState = app.bot_data["state"]
    me = app.bot
    log.info(
        "Bot turned on: @%s (id=%s), can_read_all_group_messages=%s, known_chats=%s",
        getattr(me, "username", None),
        getattr(me, "id", None),
        getattr(me, "can_read_all_group_messages", None),
        sorted(state.known_chats),
    )
    if getattr(me, "can_read_all_group_messages", True) is False:
        log.warning(
            "Group Privacy Mode is ON for @%s! Telegram will NOT send @mention messages "
            "in groups unless you either (1) disable it in @BotFather (/setprivacy -> "
            "@%s -> Disable, then remove & re-add the bot to the group) or (2) make the bot "
            "an admin in the group.",
            getattr(me, "username", None),
            getattr(me, "username", None),
        )
    try:
        await me.set_my_commands(BOT_COMMANDS)
    except Exception as exc:
        log.warning("Could not register bot commands: %s", exc)
    await _broadcast(app, STARTUP_MESSAGE)


async def on_stop(app: Application) -> None:
    state: BotState = app.bot_data["state"]
    log.info("Bot shutting off...")
    state.save_history()
    await _broadcast(app, SHUTDOWN_MESSAGE)


async def handle_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat_member = update.chat_member
    if chat_member is None:
        return
    chat = chat_member.chat
    if not allowed(update, state):
        return
    target = chat_member.new_chat_member.user
    bot_id = getattr(context.bot, "id", None)
    if bot_id is not None and target.id == bot_id:
        return

    old_status = chat_member.old_chat_member.status
    new_status = chat_member.new_chat_member.status
    actor = chat_member.from_user
    was_in_chat = old_status in {"member", "restricted", "administrator", "creator"}
    removed_by_admin = was_in_chat and (
        new_status == "kicked"
        or (new_status == "left" and actor is not None and actor.id != target.id)
    )
    if not removed_by_admin:
        return

    state.record_chat(chat.id)
    personality_name = state.store.get(chat.id)
    reply_text = _personality_reply(
        personality_name, REMOVED_USER_REPLIES, DEFAULT_REMOVED_USER_REPLY
    )
    try:
        await context.bot.send_message(chat_id=chat.id, text=reply_text)
    except Exception as exc:
        log.warning("Could not send removal message to chat %s: %s", chat.id, exc)


async def handle_my_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat_member = update.my_chat_member
    if chat_member is None:
        return
    chat = chat_member.chat
    old_status = chat_member.old_chat_member.status
    new_status = chat_member.new_chat_member.status
    if new_status in {"left", "kicked"}:
        state.remove_chat(chat.id)
        return
    if not allowed(update, state):
        return
    state.record_chat(chat.id)
    if old_status in {"left", "kicked"} and new_status in {"member", "administrator"}:
        username = getattr(context.bot, "username", None)
        hint = f"@{username}" if username else "me"
        try:
            await context.bot.send_message(
                chat_id=chat.id,
                text=f"Hii everyone! I'm here now~ Mention {hint} or reply to my messages to chat!",
            )
        except Exception as exc:
            log.warning("Could not send greeting to group %s: %s", chat.id, exc)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    active = state.store.get(chat.id)
    await update.effective_message.reply_text(
        f"Hii sweetie! I'm {active}~ Talk to me anytime in DMs or mention me in a group!\n"
        "Use /change to switch my personality, /reset for a fresh chat, or /help for commands."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    current = state.store.get(chat.id)
    bot_username = getattr(context.bot, "username", None)
    mention_hint = f"@{bot_username}" if bot_username else "@me"
    await update.effective_message.reply_text(
        f"In DMs just message me anytime, cutie! In groups, say {current}, a trigger word (/words), mention {mention_hint}, or reply to me~\n\n"
        "/start - say hi to me\n"
        "/img <prompt> - generate a quick photo\n"
        "/change [name|number] - switch personality\n"
        f"/qwen - use Groq {state.settings.groq_model} (/qwen off to switch back)\n"
        "/local - switch back to the local model\n"
        "/usage - show API or local usage stats\n"
        "/words - list group activation words\n"
        "/reset - clear our chat memory\n"
        "/status - show model, memory & status\n"
        "/reload - reload prompts, words & knowledge (admins)\n"
        "/help - show this little note\n\n"
        f"Current personality: {current}"
    )


async def words_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    anywhere = sorted(r.word for r in state.rules if r.word not in START_ONLY_WORDS)
    start_only = sorted(r.word for r in state.rules if r.word in START_ONLY_WORDS)
    active = state.store.get(chat.id)
    lines = [
        "Group Activation Words",
        f"Always active: @{getattr(context.bot, 'username', None) or 'me'}, direct replies, {active}",
    ]
    if anywhere:
        lines.append(f"Anywhere in message ({len(anywhere)}): {', '.join(anywhere)}")
    if start_only:
        lines.append(f"At start of message ({len(start_only)}): {', '.join(start_only)}")
    await send_reply(update, "\n\n".join(lines))


async def usage_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    text = _format_usage(
        state.usage,
        state.active_backend_name(chat.id),
        state.settings.groq_model,
        state.settings.model_path.name,
    )
    await update.effective_message.reply_text(text)


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    privacy = getattr(context.bot, "can_read_all_group_messages", None)
    privacy_label = (
        "off (can read mentions)" if privacy is True
        else "ON (disable in @BotFather or make admin)" if privacy is False
        else "unknown"
    )
    backend_name = state.active_backend_name(chat.id)
    model_label = (
        f"Magic ({state.settings.magic_model_path.name})"
        if backend_name == "magic"
        else f"Groq ({state.settings.groq_model})"
        if backend_name == "qwen"
        else f"Local ({state.settings.model_path.name})"
    )
    u = state.usage[backend_name]
    usage_line = f"{u['requests']} reqs | {u['total_tokens']:,} tokens"
    if backend_name == "qwen" and u.get("remaining_requests"):
        usage_line += f" | {u['remaining_requests']} reqs left"
    if state.usage["qwen"]["fallbacks"]:
        usage_line += f" | {state.usage['qwen']['fallbacks']} fallbacks"
    history_count = len(state.get_history(chat.id))
    lines = [
        "Bot Status",
        f"Personality: {state.store.get(chat.id)} ({len(state.store.names())} available)",
        f"Model: {model_label}",
        f"Usage ({backend_name}): {usage_line}",
        f"Activation words: {len(state.rules)} | Knowledge: {'loaded' if state.knowledge else 'none'}",
        f"Memory: {history_count}/{state.settings.context_messages} messages",
        f"Temp / Max tokens: {state.settings.temperature} / {state.settings.max_new_tokens}",
        f"Group privacy: {privacy_label}",
        f"Known chats: {len(state.known_chats)}",
        f"Uptime: {_format_uptime(time.monotonic() - state.started_at)}",
    ]
    await update.effective_message.reply_text("\n".join(lines))


async def qwen_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    state.record_chat(chat.id)
    if state.settings.change_admin_only and not await is_admin(update, context):
        await msg.reply_text("Only group admins can switch my model, sweetie.")
        return

    arg = (context.args[0].strip().lower() if context.args else "")
    if arg in {"off", "local", "disable", "stop"}:
        if state.backend is None:
            await msg.reply_text("Local model is disabled on this server (DISABLE_LOCAL_MODEL=true).")
            return
        state.set_backend(chat.id, "local")
        state.clear_history(chat.id)
        await msg.reply_text(
            f"Switched back to local model ({state.settings.model_path.name})~"
        )
        return

    if state.groq_backend is None:
        await msg.reply_text("Groq isn't configured yet! Set GROQ_API_KEY in .env and restart.")
        return

    state.set_backend(chat.id, "qwen")
    state.clear_history(chat.id)
    await msg.reply_text(
        f"Yay! Switched to Groq {state.settings.groq_model}~ Use /local to switch back anytime."
    )


async def img_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate a fast image via Cloudflare FLUX.1-schnell (if configured) or Pollinations."""
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    state.record_chat(chat.id)
    prompt = " ".join(context.args).strip() if context.args else ""
    if not prompt:
        await msg.reply_text("Usage: /img <what to draw>, e.g. /img cute anime cat with cherry blossoms 🌸")
        return

    try:
        await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.UPLOAD_PHOTO)
        img = await asyncio.to_thread(
            generate_image,
            prompt,
            cloudflare_account_id=state.settings.cloudflare_account_id,
            cloudflare_api_token=state.settings.cloudflare_api_token,
        )
    except Exception as exc:
        log.warning("Image generation failed for chat %s: %s", chat.id, exc)
        await msg.reply_text("Aww sorry cutie, image generator is busy right now~ Try again in a few seconds! 🥺")
        return

    secs = img.latency_ms / 1000
    caption = f"Lo ban gayi cutie~ ✨ ({secs:.1f}s · {img.provider})"
    try:
        await msg.reply_photo(photo=img.data, caption=caption)
    except BadRequest:
        await context.bot.send_photo(chat_id=chat.id, photo=img.data, caption=caption)


async def reply_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Redirect text or an AI reply to a replied-to message, ID, or t.me link."""
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    state.record_chat(chat.id)

    raw_full = (getattr(msg, "text", None) or "").strip()
    parts = raw_full.split(None, 2)
    replied = getattr(msg, "reply_to_message", None)

    target_chat: int | str = chat.id
    target_msg_id: int | None = None
    body = ""
    used_reply_to = False

    if len(parts) >= 2:
        first_arg = parts[1].strip()
        m = TME_LINK_RE.match(first_arg)
        if m:
            if len(parts) < 3:
                await msg.reply_text("Usage: /reply <https://t.me/.../12345> <your message>")
                return
            num_chat, username, msg_id = m.groups()
            target_chat = int(f"-100{num_chat}") if num_chat else f"@{username}"
            target_msg_id = int(msg_id)
            body = parts[2].strip()
        elif first_arg.isdigit():
            if len(parts) < 3:
                await msg.reply_text("Usage: /reply <message_id> <your message>")
                return
            target_msg_id = int(first_arg)
            body = parts[2].strip()
        elif replied is not None:
            # Replying directly to a message with `/reply <your text>` redirects it there.
            target_msg_id = replied.message_id
            body = raw_full.split(None, 1)[1].strip()
            used_reply_to = True
        else:
            await msg.reply_text(
                "Invalid link or ID. Usage: /reply <https://t.me/.../12345 | message_id> <text>, or reply to a message with /reply [text]"
            )
            return
    elif replied is not None:
        # Bare `/reply` while replying to a message triggers an AI reply directed at it.
        replied_text = (getattr(replied, "text", None) or getattr(replied, "caption", None) or "").strip()
        replied_user = getattr(replied, "from_user", None)
        speaker = _sender_name(replied_user, fallback="")
        replied_sticker = getattr(replied, "sticker", None)
        image_url = None
        if replied_sticker is not None:
            sticker_note = _sticker_description(replied_sticker)
            replied_text = f"{replied_text} {sticker_note}".strip()
            if getattr(state.active_backend(chat.id), "supports_vision", False):
                image_url = await _fetch_sticker_image_url(context.bot, replied_sticker)
        if not replied_text:
            replied_text = "hi"
        prompt_text = f"{speaker}: {replied_text}" if speaker else replied_text
        try:
            await context.bot.delete_message(chat_id=chat.id, message_id=msg.message_id)
        except Exception:
            pass
        redirect_update = type("_RedirectUpdate", (), {
            "effective_message": replied,
            "effective_chat": chat,
            "effective_user": replied_user,
        })()
        await _run_generation(
            redirect_update,  # type: ignore[arg-type]
            context,
            state,
            prompt_text=prompt_text,
            history_user_text=prompt_text,
            matched_rule=_match_group_rule(replied_text, state.rules, bot_username=getattr(context.bot, "username", None)),
            image_url=image_url,
        )
        return
    else:
        await msg.reply_text(
            "Usage: /reply <https://t.me/.../12345 | message_id> <text>, or reply to a message with /reply [text]"
        )
        return

    try:
        sent = await context.bot.send_message(
            chat_id=target_chat,
            reply_to_message_id=target_msg_id,
            text=body,
        )
    except Exception as exc:
        await msg.reply_text(f"Could not reply to message {target_msg_id}: {exc}")
        return

    if used_reply_to:
        try:
            await context.bot.delete_message(chat_id=chat.id, message_id=msg.message_id)
        except Exception:
            pass
        return
    await msg.reply_text(
        f"Replied to message {target_msg_id} in {target_chat} (sent #{getattr(sent, 'message_id', '?')})~"
    )


async def del_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner-only command to delete a message by t.me link, message ID, or reply."""
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    if not _is_reload_allowed_user(update.effective_user):
        await msg.reply_text("Sorry cutie, only the owner can use /del~")
        return

    target_chat: int | str = chat.id
    target_msg_id: int | None = None
    if context.args:
        raw = context.args[0].strip()
        if raw.isdigit():
            target_msg_id = int(raw)
        else:
            m = TME_LINK_RE.match(raw)
            if not m:
                await msg.reply_text("Usage: /del <https://t.me/.../12345 | message_id> or reply with /del")
                return
            num_chat, username, msg_id = m.groups()
            target_chat = int(f"-100{num_chat}") if num_chat else f"@{username}"
            target_msg_id = int(msg_id)
    elif msg.reply_to_message is not None:
        target_msg_id = msg.reply_to_message.message_id
    else:
        await msg.reply_text("Usage: /del <https://t.me/.../12345 | message_id> or reply with /del")
        return

    try:
        await context.bot.delete_message(chat_id=target_chat, message_id=target_msg_id)
    except Exception as exc:
        await msg.reply_text(f"Could not delete message {target_msg_id}: {exc}")
        return
    await msg.reply_text(f"Deleted message {target_msg_id} from {target_chat}~")


async def magic_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner-only command to toggle the local Qwen2.5-1.5B-Instruct backup model."""
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    if not _is_reload_allowed_user(update.effective_user):
        await msg.reply_text("Sorry cutie, only the owner can use /magic~")
        return
    state.record_chat(chat.id)
    arg = (context.args[0].strip().lower() if context.args else "")
    if arg in {"off", "disable", "stop"}:
        fallback = "qwen" if state.groq_backend is not None else "local"
        state.set_backend(chat.id, fallback)
        state.clear_history(chat.id)
        if not any(v == "magic" for v in state.chat_backends.values()):
            state.magic_backend = None
        await msg.reply_text(f"Magic mode off~ Switched back to {fallback}.")
        return
    if state.settings.disable_local_model:
        await msg.reply_text("Local magic model is disabled on this server (DISABLE_LOCAL_MODEL=true).")
        return
    if state.magic_backend is None and not state.settings.magic_model_path.is_file():
        await msg.reply_text(
            f"Magic model not found at {state.settings.magic_model_path.name}."
        )
        return
    try:
        await msg.reply_text(f"Loading magic model ({state.settings.magic_model_path.name})...")
        await asyncio.to_thread(state.ensure_magic_backend)
    except Exception as exc:
        log.exception("Failed to load magic model")
        await msg.reply_text(f"Could not load magic model: {exc}")
        return
    state.set_backend(chat.id, "magic")
    state.clear_history(chat.id)
    await msg.reply_text(
        f"✨ Magic mode ON! Using local {state.settings.magic_model_path.name}~ Send /magic off to turn off."
    )


async def local_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or not allowed(update, state) or msg is None:
        return
    state.record_chat(chat.id)
    if state.settings.change_admin_only and not await is_admin(update, context):
        await msg.reply_text("Only group admins can switch my model, sweetie.")
        return
    if state.backend is None:
        await msg.reply_text("Local model is disabled on this server (DISABLE_LOCAL_MODEL=true).")
        return
    state.set_backend(chat.id, "local")
    state.clear_history(chat.id)
    await msg.reply_text(
        f"Switched back to local model ({state.settings.model_path.name})~"
    )


async def _send_change_options(update: Update, state: BotState) -> None:
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or msg is None:
        return
    names = state.store.names()
    current = state.store.get(chat.id)
    lines = [f"Personalities (current: {current})\n"]
    for i, name in enumerate(names, 1):
        marker = " <-- active" if name == current else ""
        lines.append(f"{i}. {name}{marker}")
    lines.append("\nSend /change <name|number> or tap a button~")

    buttons = [
        InlineKeyboardButton(
            f"✓ {name}" if name == current else name, callback_data=f"change:{i}"
        )
        for i, name in enumerate(names, 1)
    ]
    keyboard = InlineKeyboardMarkup([buttons[i:i + 2] for i in range(0, len(buttons), 2)])
    await msg.reply_text("\n".join(lines), reply_markup=keyboard)


async def _apply_change(update: Update, state: BotState, query: str) -> None:
    chat = update.effective_chat
    msg = update.effective_message
    if chat is None or msg is None:
        return
    try:
        name = state.store.resolve(query)
        state.store.set(chat.id, name)
    except LookupError as exc:
        await msg.reply_text(f"{exc}. Use /change to see the list, cutie!")
        return
    state.clear_history(chat.id)
    names = state.store.names()
    await msg.reply_text(
        f"Yay! Personality switched to {name} ({names.index(name) + 1}/{len(names)})~"
    )


async def change_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    if state.settings.change_admin_only and not await is_admin(update, context):
        await update.effective_message.reply_text("Only group admins can change my personality, sweetie.")
        return
    if context.args:
        await _apply_change(update, state, " ".join(context.args))
    else:
        await _send_change_options(update, state)


async def change_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None:
        return
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state):
        await query.answer()
        return
    if state.settings.change_admin_only and not await is_admin(update, context):
        await query.answer("Only group admins can change my personality, sweetie.", show_alert=True)
        return
    try:
        index = int((query.data or "").split(":", 1)[1]) - 1
    except (IndexError, ValueError):
        await query.answer()
        await query.edit_message_text("That option is no longer available. Use /change.")
        return
    names = state.store.names()
    await query.answer()
    if not 0 <= index < len(names):
        await query.edit_message_text("That option is no longer available. Use /change.")
        return
    name = state.store.set(chat.id, names[index])
    state.clear_history(chat.id)
    await query.edit_message_text(f"Yay! Personality switched to {name}~")


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    state.clear_history(chat.id)
    await update.effective_message.reply_text(
        "All fresh and cozy again, love! What should we talk about now?"
    )


def _is_reload_allowed_user(user) -> bool:
    username = (getattr(user, "username", None) or "").strip().lstrip("@").casefold()
    return bool(username and username in RELOAD_ALLOWED_USERNAMES)


async def reload_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    chat = update.effective_chat
    if chat is None or not allowed(update, state) or update.effective_message is None:
        return
    state.record_chat(chat.id)
    if not _is_reload_allowed_user(update.effective_user) and not await is_admin(update, context):
        await update.effective_message.reply_text("Only group admins can reload my files, sweetie.")
        return
    try:
        state.reload_files()
    except (ValueError, OSError) as exc:
        await update.effective_message.reply_text(f"Oopsie, reload failed: {exc}")
        return
    count = len(state.store.names())
    word = "personality" if count == 1 else "personalities"
    kb_state = f"{len(state.knowledge)} chars" if state.knowledge else "none"
    await update.effective_message.reply_text(
        f"Yay! Reloaded prompt, {count} {word}, {len(state.rules)} activation words, and knowledge ({kb_state})~"
    )


def _sticker_description(sticker) -> str:
    emoji = (getattr(sticker, "emoji", None) or "").strip()
    set_name = (getattr(sticker, "set_name", None) or "").strip()
    parts = ["sent a sticker"]
    if emoji:
        parts.append(emoji)
    if set_name:
        parts.append(f'from pack "{set_name}"')
    return "[" + " ".join(parts) + "]"


def _guess_image_mime(file_path: str | None, default: str = "image/webp") -> str:
    lower = (file_path or "").lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    return default


def _extract_video_frame_png(video_bytes: bytes) -> bytes | None:
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "sticker.webm"
        out_path = Path(tmp) / "frame.png"
        in_path.write_bytes(video_bytes)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(in_path),
                    "-vf", "thumbnail,scale='min(512,iw)':'min(512,ih)':force_original_aspect_ratio=decrease",
                    "-frames:v", "1", str(out_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=True,
            )
            if out_path.is_file():
                return out_path.read_bytes()
        except Exception as exc:
            log.warning("Could not extract frame from video sticker: %s", exc)
    return None


async def _fetch_sticker_image_url(bot, sticker) -> str | None:
    """Download a Telegram sticker (or its frame/thumbnail) as a vision data URL."""
    if sticker is None:
        return None
    is_animated = bool(getattr(sticker, "is_animated", False))
    is_video = bool(getattr(sticker, "is_video", False))
    thumb = getattr(sticker, "thumbnail", None)
    try:
        if not is_animated and not is_video:
            file_obj = await bot.get_file(sticker.file_id)
            raw = bytes(await file_obj.download_as_bytearray())
            if len(raw) > MAX_STICKER_BYTES:
                return None
            return make_image_data_url(raw, _guess_image_mime(getattr(file_obj, "file_path", None)))

        if is_video:
            file_obj = await bot.get_file(sticker.file_id)
            raw = bytes(await file_obj.download_as_bytearray())
            if len(raw) <= MAX_STICKER_BYTES:
                png = await asyncio.to_thread(_extract_video_frame_png, raw)
                if png:
                    return make_image_data_url(png, "image/png")

        if thumb is not None:
            file_obj = await bot.get_file(thumb.file_id)
            raw = bytes(await file_obj.download_as_bytearray())
            if len(raw) <= MAX_STICKER_BYTES:
                return make_image_data_url(raw, _guess_image_mime(getattr(file_obj, "file_path", None)))
    except Exception as exc:
        log.warning("Could not download sticker image: %s", exc)
    return None


async def _run_generation(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    state: BotState,
    *,
    prompt_text: str,
    history_user_text: str,
    matched_rule: ActivationRule | None,
    image_url: str | None = None,
) -> None:
    message = update.effective_message
    chat = update.effective_chat
    assert message is not None and chat is not None
    personality_name = state.store.get(chat.id)
    history = list(state.get_history(chat.id))
    recent_bot = [turn.text for turn in history if turn.role == "assistant"][-3:]
    use_knowledge = _needs_knowledge(prompt_text, matched_rule)
    selected_knowledge = state.knowledge_for(chat.id, prompt_text) if use_knowledge else ""
    global_prompt = state.system_prompt
    if selected_knowledge:
        global_prompt = (
            f"{global_prompt}\n\n"
            "TECHNICAL KNOWLEDGE (use when relevant; for technical/kernel/flashing questions, "
            "you may write up to 120 words with accurate steps/commands while keeping your friendly tone):\n"
            f"{selected_knowledge}"
        )
    system = build_system_prompt(
        global_prompt=global_prompt,
        personality=state.store.prompt(personality_name),
        personality_name=personality_name,
        rule=matched_rule,
    )

    answer = ""
    backend_name = state.active_backend_name(chat.id)
    backend = state.active_backend(chat.id)
    used_backend_name = backend_name
    used_backend = backend
    try:
        async with _keep_typing(context.bot, chat.id):
            for attempt in range(MAX_GENERATION_ATTEMPTS):
                attempt_history = history if attempt < MAX_GENERATION_ATTEMPTS - 1 else []
                use_image = bool(image_url and getattr(used_backend, "supports_vision", False))
                messages: list[dict] = build_messages(
                    system_prompt=system,
                    history=attempt_history,
                    user_text=prompt_text,
                    rule=matched_rule,
                )
                if use_image and image_url:
                    messages[-1] = {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": str(messages[-1]["content"])},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                temperature = min(1.1, state.settings.temperature + attempt * 0.15)
                try:
                    raw_answer = await asyncio.to_thread(
                        used_backend.generate,
                        messages,
                        state.settings.max_new_tokens,
                        temperature,
                    )
                except Exception as exc:
                    if used_backend_name == "qwen" and state.backend is not None:
                        log.warning(
                            "Groq API failed for chat %s (%s); falling back to local model.",
                            chat.id,
                            exc,
                        )
                        state.record_qwen_error(fell_back=True)
                        used_backend_name = "local"
                        used_backend = state.backend
                        # Local models don't accept vision image_url content blocks.
                        fallback_messages = build_messages(
                            system_prompt=system,
                            history=attempt_history,
                            user_text=prompt_text,
                            rule=matched_rule,
                        )
                        raw_answer = await asyncio.to_thread(
                            used_backend.generate,
                            fallback_messages,
                            state.settings.max_new_tokens,
                            temperature,
                        )
                    else:
                        if used_backend_name == "qwen":
                            state.record_qwen_error(fell_back=False)
                        raise
                answer = clean_response(raw_answer, personality_name=personality_name)
                state.record_usage(used_backend_name, used_backend, answer=answer)
                if answer and (not recent_bot or not _is_too_similar(answer, recent_bot)):
                    break
    except Exception as exc:
        if "429" in str(exc):
            log.warning("All Groq models rate-limited for chat %s: %s", chat.id, exc)
            await message.reply_text("Aww cuties, my API limit is taking a little nap~ Try again in a bit! 🥺")
            return
        log.exception("Inference failed for chat %s", chat.id)
        await message.reply_text("Aww sorry love, my brain got a little dizzy. Try again in a sec?")
        return

    if not answer:
        answer = "Aww, I got a bit shy and couldn't think of what to say! Tell me again, cutie?"

    chat_history = state.get_history(chat.id)
    chat_history.append(ChatTurn("user", history_user_text[:MAX_CONTEXT_CHARS]))
    chat_history.append(ChatTurn("assistant", answer[:MAX_CONTEXT_CHARS]))
    state.save_history()

    await send_reply(update, answer)


async def handle_sticker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    message = update.effective_message
    chat = update.effective_chat
    if message is None or chat is None or not allowed(update, state):
        return
    sticker = getattr(message, "sticker", None)
    if sticker is None:
        return
    state.record_chat(chat.id)
    sender = update.effective_user
    bot_id = getattr(context.bot, "id", None)
    if sender is not None:
        if sender.id == bot_id:
            return
        if sender.is_bot and sender.id != ANONYMOUS_ADMIN_ID:
            return

    desc = _sticker_description(sticker)
    is_group = chat.type.endswith("group")
    if is_group:
        reply = getattr(message, "reply_to_message", None)
        reply_user = getattr(reply, "from_user", None)
        replied_to_bot = bool(reply_user is not None and bot_id is not None and reply_user.id == bot_id)
        if not replied_to_bot:
            state.record_ambient(chat.id, f"{_sender_name(sender)}: {desc}")
            return
        ambient_lines = list(state.ambient.get(chat.id, ()))
        prompt_text = _build_group_user_text(message, sender, desc, bot_id, ambient_lines)
        history_user_text = f"{_sender_name(sender)}: {desc}"
        state.ambient.pop(chat.id, None)
    else:
        prompt_text = desc
        history_user_text = desc

    backend = state.active_backend(chat.id)
    image_url = None
    if getattr(backend, "supports_vision", False):
        image_url = await _fetch_sticker_image_url(context.bot, sticker)
        if image_url:
            prompt_text = f"{prompt_text}\nReact naturally to this sticker in character."

    await _run_generation(
        update,
        context,
        state,
        prompt_text=prompt_text,
        history_user_text=history_user_text,
        matched_rule=None,
        image_url=image_url,
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    state = state_of(context)
    message = update.effective_message
    chat = update.effective_chat
    if message is None or chat is None or not allowed(update, state):
        return
    state.record_chat(chat.id)
    sender = update.effective_user
    bot_id = getattr(context.bot, "id", None)
    bot_username = getattr(context.bot, "username", None)
    raw_text = (getattr(message, "text", None) or getattr(message, "caption", None) or "").strip()
    sender_username = (getattr(sender, "username", None) or "").strip().lstrip("@").casefold()
    if sender_username == MARKINIM_BOT_USERNAME and MARKINIM_TRIGGER_RE.search(raw_text):
        personality_name = state.store.get(chat.id)
        tease = _personality_reply(personality_name, MARKINIM_REPLIES, DEFAULT_MARKINIM_REPLY)
        log.info("Replying to @MarkinimBot #fce/#adb in chat %s", chat.id)
        await send_reply(update, tease)
        return

    if sender is not None:
        if sender.id == bot_id:
            return
        if sender.is_bot and sender.id != ANONYMOUS_ADMIN_ID:
            log.debug("Ignoring message from bot %s in chat %s", sender.id, chat.id)
            return
    if not raw_text:
        return

    personality_name = state.store.get(chat.id)
    matched_rule: ActivationRule | None = None
    is_group = chat.type.endswith("group")
    if is_group:
        addressed = _is_group_addressed(
            message, context.bot, trigger_words=(personality_name,)
        )
        matched_rule = _match_group_rule(raw_text, state.rules, bot_username=bot_username)
        if not addressed and matched_rule is None:
            state.record_ambient(chat.id, f"{_sender_name(sender)}: {raw_text}")
            log.debug(
                "Ignored group message in chat %s (not addressed to @%s or activation word)",
                chat.id,
                bot_username,
            )
            return
        cleaned = _strip_mention(raw_text, bot_username) or "hi"
        ambient_lines = list(state.ambient.get(chat.id, ()))
        prompt_text = _build_group_user_text(message, sender, cleaned, bot_id, ambient_lines)
        history_user_text = f"{_sender_name(sender)}: {cleaned}"
        state.ambient.pop(chat.id, None)
        log.info(
            "Group message accepted in chat %s (rule=%s): %r",
            chat.id,
            matched_rule.word if matched_rule else "mention/name",
            cleaned[:80],
        )
    else:
        matched_rule = _match_group_rule(raw_text, state.rules, bot_username=bot_username)
        prompt_text = raw_text
        history_user_text = raw_text

    replied_sticker = getattr(getattr(message, "reply_to_message", None), "sticker", None)
    image_url = None
    backend = state.active_backend(chat.id)
    if replied_sticker is not None:
        sticker_note = _sticker_description(replied_sticker)
        prompt_text = f"{prompt_text}\n(User is replying to this sticker: {sticker_note})"
        history_user_text = f"{history_user_text} {sticker_note}"
        if getattr(backend, "supports_vision", False):
            image_url = await _fetch_sticker_image_url(context.bot, replied_sticker)

    await _run_generation(
        update,
        context,
        state,
        prompt_text=prompt_text,
        history_user_text=history_user_text,
        matched_rule=matched_rule,
        image_url=image_url,
    )


def build_app(settings: Settings, dry_run: bool = False) -> Application:
    state = BotState.load(settings, dry_run=dry_run)
    app = (
        Application.builder()
        .token(settings.bot_token)
        .post_init(on_startup)
        .post_stop(on_stop)
        .build()
    )
    app.bot_data["state"] = state

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("img", img_command))
    app.add_handler(CommandHandler("image", img_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("change", change_command))
    app.add_handler(CommandHandler("qwen", qwen_command))
    app.add_handler(CommandHandler("local", local_command))
    app.add_handler(CommandHandler("magic", magic_command))
    app.add_handler(CommandHandler("reply", reply_command))
    app.add_handler(CommandHandler("del", del_command))
    app.add_handler(CommandHandler("usage", usage_command))
    app.add_handler(CommandHandler("words", words_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("reload", reload_command))
    app.add_handler(CallbackQueryHandler(change_callback, pattern=r"^change:\d+$"))
    app.add_handler(ChatMemberHandler(handle_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER))
    app.add_handler(ChatMemberHandler(handle_chat_member, ChatMemberHandler.CHAT_MEMBER))
    app.add_handler(MessageHandler(filters.Sticker.ALL, handle_sticker))
    app.add_handler(MessageHandler((filters.TEXT | filters.CAPTION) & ~filters.COMMAND, handle_message))
    return app


def _start_health_server(port: int | None = None) -> ThreadingHTTPServer | None:
    """Serve lightweight HTTP 200 GET/HEAD endpoints on 0.0.0.0:$PORT for Render & UptimeRobot."""
    if port is None:
        raw_port = os.getenv("PORT", "").strip()
        if not raw_port:
            if not os.getenv("RENDER", "").strip():
                return None
            raw_port = "10000"
        try:
            port = int(raw_port)
        except ValueError:
            log.warning("Invalid PORT value %r; falling back to 10000.", raw_port)
            port = 10000

    started_at = time.monotonic()

    class _HealthHandler(BaseHTTPRequestHandler):
        def _send_headers(self, code: int, content_type: str = "application/json; charset=utf-8", length: int = 0) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _handle(self, send_body: bool) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/favicon.ico":
                self._send_headers(204, "image/x-icon", 0)
                return
            if path not in {"/", "/health", "/healthz", "/ping"}:
                body = b'{"status":"not_found"}'
                self._send_headers(404, length=len(body))
                if send_body:
                    self.wfile.write(body)
                return
            body = json.dumps(
                {"status": "ok", "uptime_s": int(time.monotonic() - started_at)}
            ).encode("utf-8")
            self._send_headers(200, length=len(body))
            if send_body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            self._handle(send_body=True)

        def do_HEAD(self) -> None:
            self._handle(send_body=False)

        def log_message(self, format: str, *args) -> None:
            return

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = _ReusableThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    log.info("Health check server listening on 0.0.0.0:%s (/health)", port)
    print(f"Listening on 0.0.0.0:{port}", flush=True)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Cute Telegram chatbot with local GGUF LLM")
    parser.add_argument("--model", type=Path, help="Override MODEL_PATH from .env")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading (test flow only)")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    # Prevent httpx from logging full Telegram bot URLs (which contain the bot token).
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model_path=args.model)
    if not settings.bot_token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env (see .env.example)")

    _start_health_server()
    build_app(settings, dry_run=args.dry_run).run_polling(
        allowed_updates=["message", "edited_message", "callback_query", "my_chat_member", "chat_member"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
