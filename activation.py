"""Activation-word parsing and message matching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SEPARATOR = " - "
LEADING_TRIM = " \t\r\n,:;-–—!?."


@dataclass(frozen=True)
class ActivationRule:
    word: str
    guidance: str
    line_number: int

    @property
    def pattern(self) -> re.Pattern[str]:
        return re.compile(r"(?<!\w)" + re.escape(self.word) + r"(?!\w)", re.IGNORECASE)


@dataclass(frozen=True)
class ActivationMatch:
    rule: ActivationRule
    request: str  # text written by the user after the activation word


def load_activation_words(path: Path) -> list[ActivationRule]:
    """Load ``word - guidance prompt`` lines, longest words first."""
    rules: list[ActivationRule] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or SEPARATOR not in line:
            continue
        word, guidance = line.split(SEPARATOR, 1)
        word = word.strip().lower()
        guidance = guidance.strip()
        if not word or not guidance:
            continue
        if word in seen:
            raise ValueError(f"Duplicate activation word {word!r} at {path}:{line_no}")
        seen.add(word)
        rules.append(ActivationRule(word=word, guidance=guidance, line_number=line_no))
    if not rules:
        raise ValueError(f"No activation rules found in {path}")
    # Longest first so "code review" beats "code" / "review".
    return sorted(rules, key=lambda r: (-len(r.word), r.word))


def _strip_bot_mention(text: str, bot_username: str | None) -> str:
    text = text.lstrip()
    if bot_username and text.startswith("@"):
        mention = re.match(r"^@" + re.escape(bot_username) + r"\b", text, re.IGNORECASE)
        if mention:
            text = text[mention.end():].lstrip(LEADING_TRIM)
    return text


def match_activation(
    text: str,
    rules: list[ActivationRule],
    *,
    mode: str = "start",
    bot_username: str | None = None,
) -> ActivationMatch | None:
    """Return the first matching activation rule and the user's remaining request."""
    cleaned = _strip_bot_mention(text, bot_username)
    if not cleaned:
        return None

    for rule in rules:
        m = (
            rule.pattern.match(cleaned)
            if mode == "start"
            else rule.pattern.search(cleaned)
        )
        if not m:
            continue
        if mode == "anywhere" and m.start() > 0:
            # Avoid triggering on words inside URLs, code or identifiers.
            before = cleaned[m.start() - 1]
            if before in "/.@_":
                continue
        request = cleaned[m.end():].lstrip(LEADING_TRIM)
        return ActivationMatch(rule=rule, request=request)
    return None
