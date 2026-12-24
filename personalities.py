"""Multi-personality definitions and per-chat selection state."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

HEADER = re.compile(r"^===\s*(.+?)\s*===$")


def load_personalities(path: Path) -> dict[str, str]:
    """Parse ``=== Name ===`` blocks into an ordered name -> system prompt mapping."""
    personalities: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if current is not None:
            body = "\n".join(lines).strip()
            if not body:
                raise ValueError(f"Personality {current!r} in {path} has an empty prompt")
            if current in personalities:
                raise ValueError(f"Duplicate personality {current!r} in {path}")
            personalities[current] = body

    for raw in path.read_text(encoding="utf-8").splitlines():
        m = HEADER.match(raw.strip())
        if m:
            flush()
            current = m.group(1).strip()
            lines = []
        elif current is None:
            if raw.strip() and not raw.lstrip().startswith("#"):
                raise ValueError(f"Expected '=== Name ===' header in {path}, got: {raw!r}")
        else:
            lines.append(raw)
    flush()

    if not personalities:
        raise ValueError(f"No personalities found in {path}")
    return personalities


class PersonalityStore:
    """Thread-safe per-chat personality selection persisted to JSON."""

    def __init__(self, personalities: dict[str, str], state_file: Path) -> None:
        self._lock = threading.Lock()
        self._state_file = state_file
        self.reload(personalities)

    def reload(self, personalities: dict[str, str]) -> None:
        if not personalities:
            raise ValueError("At least one personality is required")
        with self._lock:
            self._personalities = personalities
            self._default = next(iter(personalities))
            self._chats: dict[int, str] = {}
            if self._state_file.exists():
                try:
                    data = json.loads(self._state_file.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    data = {}
                if isinstance(data, dict):
                    for key, value in data.items():
                        try:
                            chat_id = int(key)
                        except (TypeError, ValueError):
                            continue
                        if isinstance(value, str) and value in personalities:
                            self._chats[chat_id] = value

    @property
    def default(self) -> str:
        with self._lock:
            return self._default

    def names(self) -> list[str]:
        with self._lock:
            return list(self._personalities)

    def prompt(self, name: str) -> str:
        with self._lock:
            return self._personalities[name]

    def get(self, chat_id: int) -> str:
        with self._lock:
            return self._chats.get(chat_id, self._default)

    def set(self, chat_id: int, name: str) -> str:
        with self._lock:
            if name not in self._personalities:
                raise KeyError(name)
            self._chats[chat_id] = name
            payload = {str(k): v for k, v in self._chats.items()}
            tmp = self._state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._state_file)
            return name

    def resolve(self, query: str) -> str:
        """Resolve a 1-based index, exact name, or unique substring; raise LookupError."""
        q = query.strip()
        names = self.names()
        if q.isdigit():
            index = int(q) - 1
            if 0 <= index < len(names):
                return names[index]
            raise LookupError(f"Number out of range (1-{len(names)})")
        lower = q.casefold()
        exact = [n for n in names if n.casefold() == lower]
        if exact:
            return exact[0]
        partial = [n for n in names if lower in n.casefold()]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise LookupError(f"Ambiguous personality {q!r}: {', '.join(partial)}")
        raise LookupError(f"Unknown personality {q!r}")
