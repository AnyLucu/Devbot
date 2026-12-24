"""Local Telegram-style web GUI to control the bot, send replies, and edit prompts."""

from __future__ import annotations

import argparse
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from config import BASE_DIR, Settings
from llm import GroqBackend, clean_response
from personalities import PersonalityStore, load_personalities

STATIC_INDEX = BASE_DIR / "gui_static" / "index.html"
EDITABLE_FILES = {
    "personalities.txt": "personalities.txt",
    "system_prompt.txt": "system_prompt.txt",
    "activation_words.txt": "activation_words.txt",
    "knowledge.txt": "knowledge.txt",
    "knowledge_air.txt": "knowledge_air.txt",
}
DEFAULT_CHAT_LABELS = {
    "-1003969681826": ("REDMI 15C 5G / 15R 5G / 17C 5G | POCO C85 5G", "supergroup", "tornado"),
    "-1003873616040": ("REDMI 13C / 13R 5G | POCO M6 5G", "supergroup", "air"),
}
TME_LINK_RE = re.compile(
    r"^(?:https?://)?(?:t\.me|telegram\.me)/(?:c/(\d+)|([A-Za-z0-9_]+))/(\d+)(?:\?.*)?$"
)


def parse_telegram_link(raw: str) -> tuple[str | None, int | None]:
    """Parse a t.me message link into (chat_id_or_at_username, reply_to_message_id)."""
    value = raw.strip()
    if not value:
        return None, None
    if value.isdigit():
        return None, int(value)
    m = TME_LINK_RE.match(value)
    if not m:
        return None, None
    numeric_chat, username, msg_id = m.groups()
    if numeric_chat:
        return f"-100{numeric_chat}", int(msg_id)
    return f"@{username}", int(msg_id)


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class GuiController:
    """Thread-safe controller reading/writing the bot's shared files and calling APIs."""

    def __init__(self, settings: Settings, *, data_dir: Path | None = None) -> None:
        self.settings = settings
        self.data_dir = data_dir or settings.state_file.parent
        self.chats_file = self.data_dir / "chats.json"
        self.history_file = self.data_dir / "history.json"
        self.state_file = self.data_dir / "state.json"
        self.backends_file = self.data_dir / "backends.json"
        self.usage_file = self.data_dir / "usage.json"
        self._lock = threading.Lock()
        self._chat_meta_cache: dict[str, dict[str, Any]] = {}
        self._bot_info_cache: dict[str, Any] | None = None

    def _tg_call(self, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.settings.bot_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is missing in .env")
        url = f"https://api.telegram.org/bot{self.settings.bot_token}/{method}"
        resp = httpx.post(url, json=payload or {}, timeout=20.0)
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(data.get("description") or f"Telegram API error ({resp.status_code})")
        return data["result"]

    def get_bot_info(self, *, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._bot_info_cache is not None and not refresh:
                return self._bot_info_cache
        if not self.settings.bot_token:
            return {"username": "offline", "first_name": "Bot", "id": None}
        try:
            me = self._tg_call("getMe")
            info = {
                "id": me.get("id"),
                "username": me.get("username", ""),
                "first_name": me.get("first_name", "Bot"),
                "can_read_all_group_messages": me.get("can_read_all_group_messages"),
            }
        except Exception as exc:
            info = {"username": "error", "first_name": "Bot", "error": str(exc)}
        with self._lock:
            self._bot_info_cache = info
        return info

    def _resolve_chat_meta(self, chat_id: str, *, fetch_remote: bool = False) -> dict[str, Any]:
        with self._lock:
            cached = self._chat_meta_cache.get(chat_id)
        if cached and not fetch_remote:
            return cached

        title, chat_type, codename = DEFAULT_CHAT_LABELS.get(
            chat_id, (chat_id, "group" if chat_id.startswith("-") else "private", "")
        )
        username = ""
        if fetch_remote and self.settings.bot_token:
            try:
                target: int | str = int(chat_id) if re.fullmatch(r"-?\d+", chat_id) else chat_id
                chat = self._tg_call("getChat", {"chat_id": target})
                title = chat.get("title") or " ".join(
                    x for x in (chat.get("first_name", ""), chat.get("last_name", "")) if x
                ).strip() or chat.get("username") or title
                chat_type = chat.get("type", chat_type)
                username = chat.get("username", "")
            except Exception:
                pass
        meta = {
            "id": chat_id,
            "title": title,
            "type": chat_type,
            "username": username,
            "codename": codename,
        }
        with self._lock:
            self._chat_meta_cache[chat_id] = meta
        return meta

    def get_personalities(self) -> list[str]:
        return list(load_personalities(self.settings.personalities_file))

    def snapshot(self, *, fetch_remote: bool = False) -> dict[str, Any]:
        personalities = self.get_personalities()
        default_personality = personalities[0] if personalities else ""
        chat_ids_raw = _read_json(self.chats_file, [])
        history_raw = _read_json(self.history_file, {})
        state_raw = _read_json(self.state_file, {})
        backends_raw = _read_json(self.backends_file, {})
        usage_raw = _read_json(self.usage_file, {"qwen": {}, "local": {}})

        ids: list[str] = []
        seen: set[str] = set()
        for source in (
            [str(x) for x in chat_ids_raw if isinstance(x, (int, str))],
            list(DEFAULT_CHAT_LABELS.keys()),
            list(history_raw.keys()) if isinstance(history_raw, dict) else [],
        ):
            for item in source:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    ids.append(s)

        default_backend = "qwen" if self.settings.groq_api_key else "local"
        chats: list[dict[str, Any]] = []
        for cid in ids:
            meta = self._resolve_chat_meta(cid, fetch_remote=fetch_remote)
            turns = history_raw.get(cid, []) if isinstance(history_raw, dict) else []
            last_text = turns[-1].get("text", "") if turns else ""
            chats.append(
                {
                    **meta,
                    "personality": state_raw.get(cid, default_personality)
                    if isinstance(state_raw, dict)
                    else default_personality,
                    "backend": backends_raw.get(cid, default_backend)
                    if isinstance(backends_raw, dict)
                    else default_backend,
                    "messages": turns if isinstance(turns, list) else [],
                    "last_message": last_text,
                    "message_count": len(turns) if isinstance(turns, list) else 0,
                }
            )

        return {
            "bot": self.get_bot_info(refresh=fetch_remote),
            "chats": chats,
            "personalities": personalities,
            "groq_configured": bool(self.settings.groq_api_key),
            "groq_model": self.settings.groq_model,
            "local_model": self.settings.model_path.name,
            "usage": usage_raw,
            "editable_files": list(EDITABLE_FILES.keys()),
        }

    def add_chat(self, raw_target: str) -> dict[str, Any]:
        target = raw_target.strip()
        if not target:
            raise ValueError("Enter a chat ID (e.g. -1001234567890) or @username")
        parsed_chat, _ = parse_telegram_link(target)
        if parsed_chat:
            target = parsed_chat
        resolved_id = target
        if self.settings.bot_token:
            param: int | str = int(target) if re.fullmatch(r"-?\d+", target) else target
            chat = self._tg_call("getChat", {"chat_id": param})
            resolved_id = str(chat["id"])
            title = chat.get("title") or " ".join(
                x for x in (chat.get("first_name", ""), chat.get("last_name", "")) if x
            ).strip() or chat.get("username") or resolved_id
            with self._lock:
                self._chat_meta_cache[resolved_id] = {
                    "id": resolved_id,
                    "title": title,
                    "type": chat.get("type", "private"),
                    "username": chat.get("username", ""),
                    "codename": DEFAULT_CHAT_LABELS.get(resolved_id, ("", "", ""))[2],
                }
        with self._lock:
            existing = _read_json(self.chats_file, [])
            if not isinstance(existing, list):
                existing = []
            try:
                numeric_id: int | str = int(resolved_id)
            except ValueError:
                numeric_id = resolved_id
            if numeric_id not in existing and str(numeric_id) not in [str(x) for x in existing]:
                existing.append(numeric_id)
                _write_json(self.chats_file, existing)
        return self._resolve_chat_meta(resolved_id)

    def send_message(self, chat_id: str, text: str, reply_to: str = "") -> dict[str, Any]:
        body = text.strip()
        if not body:
            raise ValueError("Message cannot be empty")
        target_chat = chat_id.strip()
        parsed_chat, parsed_msg_id = parse_telegram_link(reply_to)
        if parsed_chat and not target_chat:
            target_chat = parsed_chat
        elif parsed_chat and target_chat and target_chat != parsed_chat:
            # Prefer the link's chat if the user pasted a full t.me link.
            target_chat = parsed_chat
        if not target_chat:
            raise ValueError("Select a chat or paste a t.me link first")

        payload: dict[str, Any] = {
            "chat_id": int(target_chat) if re.fullmatch(r"-?\d+", target_chat) else target_chat,
            "text": body,
        }
        if parsed_msg_id is not None:
            payload["reply_to_message_id"] = parsed_msg_id

        result = self._tg_call("sendMessage", payload)
        actual_chat_id = str(result.get("chat", {}).get("id", target_chat))

        with self._lock:
            chats = _read_json(self.chats_file, [])
            if not isinstance(chats, list):
                chats = []
            if actual_chat_id not in [str(x) for x in chats]:
                chats.append(int(actual_chat_id) if re.fullmatch(r"-?\d+", actual_chat_id) else actual_chat_id)
                _write_json(self.chats_file, chats)

            history = _read_json(self.history_file, {})
            if not isinstance(history, dict):
                history = {}
            turns = history.setdefault(actual_chat_id, [])
            if not isinstance(turns, list):
                turns = []
                history[actual_chat_id] = turns
            turns.append({"role": "assistant", "text": body[:600]})
            history[actual_chat_id] = turns[-max(self.settings.context_messages, 20):]
            _write_json(self.history_file, history)

        return {
            "message_id": result.get("message_id"),
            "chat_id": actual_chat_id,
            "text": body,
            "reply_to_message_id": parsed_msg_id,
        }

    def delete_message(self, chat_id: str, link_or_id: str) -> dict[str, Any]:
        target_chat = chat_id.strip()
        parsed_chat, parsed_msg_id = parse_telegram_link(link_or_id)
        if parsed_chat:
            target_chat = parsed_chat
        if not target_chat:
            raise ValueError("Select a chat or paste a full https://t.me/.../<id> link")
        if parsed_msg_id is None:
            raise ValueError("Enter a message ID or full https://t.me/.../<id> link")
        payload: dict[str, Any] = {
            "chat_id": int(target_chat) if re.fullmatch(r"-?\d+", target_chat) else target_chat,
            "message_id": parsed_msg_id,
        }
        self._tg_call("deleteMessage", payload)
        return {"chat_id": target_chat, "message_id": parsed_msg_id}

    def set_personality(self, chat_id: str, personality: str) -> str:
        cid = int(chat_id)
        personalities = load_personalities(self.settings.personalities_file)
        if personality not in personalities:
            raise ValueError(f"Unknown personality: {personality}")
        store = PersonalityStore(personalities, self.state_file)
        store.set(cid, personality)
        return personality

    def set_backend(self, chat_id: str, backend: str) -> str:
        if backend not in {"qwen", "local"}:
            raise ValueError("Backend must be 'qwen' or 'local'")
        with self._lock:
            data = _read_json(self.backends_file, {})
            if not isinstance(data, dict):
                data = {}
            data[str(chat_id)] = backend
            _write_json(self.backends_file, data)
        return backend

    def reset_history(self, chat_id: str) -> None:
        with self._lock:
            data = _read_json(self.history_file, {})
            if isinstance(data, dict):
                data.pop(str(chat_id), None)
                _write_json(self.history_file, data)

    def read_editable_file(self, name: str) -> str:
        if name not in EDITABLE_FILES:
            raise ValueError(f"File not allowed: {name}")
        path = self.settings.personalities_file.parent / EDITABLE_FILES[name]
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def write_editable_file(self, name: str, content: str) -> None:
        if name not in EDITABLE_FILES:
            raise ValueError(f"File not allowed: {name}")
        path = self.settings.personalities_file.parent / EDITABLE_FILES[name]
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        # Validate personalities.txt before replacing so a typo can't break the bot.
        if name == "personalities.txt":
            try:
                load_personalities(tmp)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        tmp.replace(path)

    def rewrite_in_character(self, text: str, personality: str) -> str:
        if not text.strip():
            raise ValueError("Type a message first")
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing in .env")
        personalities = load_personalities(self.settings.personalities_file)
        chosen = personality if personality in personalities else next(iter(personalities))
        backend = GroqBackend(self.settings.groq_api_key, model=self.settings.groq_model)
        messages = [
            {
                "role": "system",
                "content": (
                    f"YOUR NAME IS {chosen}.\n{personalities[chosen]}\n\n"
                    "Rewrite the user's draft message so it sounds completely like you. "
                    "Keep the exact meaning, stay concise, and reply ONLY with the rewritten message."
                ),
            },
            {"role": "user", "content": text.strip()},
        ]
        raw = backend.generate(messages, max_tokens=160, temperature=0.75)
        return clean_response(raw, personality_name=chosen)


def create_server(controller: GuiController, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in {"/", "/index.html"}:
                    html = STATIC_INDEX.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/api/state":
                    refresh = qs.get("refresh", ["0"])[0] in {"1", "true"}
                    self._send_json(200, controller.snapshot(fetch_remote=refresh))
                    return
                if path == "/api/file":
                    name = qs.get("name", [""])[0]
                    content = controller.read_editable_file(name)
                    self._send_json(200, {"name": name, "content": content})
                    return
                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_body()
                if path == "/api/send":
                    res = controller.send_message(
                        str(body.get("chat_id", "")),
                        str(body.get("text", "")),
                        str(body.get("reply_to", "")),
                    )
                    self._send_json(200, {"ok": True, "result": res})
                    return
                if path == "/api/delete":
                    res = controller.delete_message(
                        str(body.get("chat_id", "")),
                        str(body.get("target", "")),
                    )
                    self._send_json(200, {"ok": True, "result": res})
                    return
                if path == "/api/chats/add":
                    meta = controller.add_chat(str(body.get("target", "")))
                    self._send_json(200, {"ok": True, "chat": meta})
                    return
                if path == "/api/personality":
                    chosen = controller.set_personality(
                        str(body.get("chat_id", "")),
                        str(body.get("personality", "")),
                    )
                    self._send_json(200, {"ok": True, "personality": chosen})
                    return
                if path == "/api/backend":
                    chosen = controller.set_backend(
                        str(body.get("chat_id", "")),
                        str(body.get("backend", "")),
                    )
                    self._send_json(200, {"ok": True, "backend": chosen})
                    return
                if path == "/api/reset":
                    controller.reset_history(str(body.get("chat_id", "")))
                    self._send_json(200, {"ok": True})
                    return
                if path == "/api/file":
                    controller.write_editable_file(
                        str(body.get("name", "")),
                        str(body.get("content", "")),
                    )
                    self._send_json(200, {"ok": True})
                    return
                if path == "/api/rewrite":
                    rewritten = controller.rewrite_in_character(
                        str(body.get("text", "")),
                        str(body.get("personality", "")),
                    )
                    self._send_json(200, {"ok": True, "text": rewritten})
                    return
                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            return

    class _ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True

    return _ReusableServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram-style web GUI for AnyLucu Bot")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind (default: 8080)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    settings = Settings.from_env()
    controller = GuiController(settings)
    server = create_server(controller, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Telegram Bot GUI running at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GUI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
