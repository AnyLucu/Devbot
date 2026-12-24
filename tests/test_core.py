"""Unit tests for config files, activation matching, personalities and prompts."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from activation import load_activation_words, match_activation
from bot import split_message
from llm import ChatTurn, build_messages, build_system_prompt
from personalities import PersonalityStore, load_personalities


class ActivationTests(unittest.TestCase):
    def test_parses_real_file(self) -> None:
        rules = load_activation_words(ROOT / "activation_words.txt")
        words = [r.word for r in rules]
        for expected in ("nezuko", "tornado", "air", "mt6835", "init_boot", "help", "review"):
            self.assertIn(expected, words)
        help_rule = next(r for r in rules if r.word == "help")
        self.assertIn("step-by-step", help_rule.guidance.lower())

    def test_parsing_custom_file_and_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "words.txt"
            p.write_text(
                "# comment\n\ncode review - check logic\nhelp - detailed help\ncode - write code\n",
                encoding="utf-8",
            )
            rules = load_activation_words(p)
            self.assertEqual([r.word for r in rules], ["code review", "code", "help"])

    def test_matching(self) -> None:
        rules = load_activation_words(ROOT / "activation_words.txt")
        m = match_activation("Help me set up pytest", rules)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.rule.word, "help")
        self.assertEqual(m.request, "me set up pytest")

        m2 = match_activation("  @DevBot, review: this function leaks memory", rules,
                              bot_username="DevBot")
        assert m2 is not None
        self.assertEqual(m2.rule.word, "review")
        self.assertEqual(m2.request, "this function leaks memory")

        self.assertIsNone(match_activation("I need help with my build", rules))
        m3 = match_activation("I need help with my build", rules, mode="anywhere")
        assert m3 is not None
        self.assertEqual(m3.rule.word, "help")
        self.assertEqual(m3.request, "with my build")
        self.assertIsNone(match_activation("developer", rules))  # word boundary


class PersonalityTests(unittest.TestCase):
    def test_parses_real_file(self) -> None:
        people = load_personalities(ROOT / "personalities.txt")
        self.assertGreaterEqual(len(people), 2)
        self.assertIn("Nezuko", people)
        self.assertIn("Developer Nezuko", people)

    def test_store_persistence_and_resolve(self) -> None:
        people = load_personalities(ROOT / "personalities.txt")
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            store = PersonalityStore(people, state)
            self.assertEqual(store.get(42), store.default)
            chosen = store.resolve("2") if len(people) > 1 else store.default
            store.set(42, chosen)
            self.assertEqual(PersonalityStore(people, state).get(42), chosen)
            self.assertEqual(store.resolve(chosen.lower()), chosen)
            self.assertEqual(store.resolve(chosen[:3]), chosen)
            with self.assertRaises(LookupError):
                store.resolve("nonexistent personality")
            with self.assertRaises(LookupError):
                store.resolve("999")

    def test_empty_prompt_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.txt"
            p.write_text("=== Empty ===\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_personalities(p)


class PromptTests(unittest.TestCase):
    def test_build_messages(self) -> None:
        rules = load_activation_words(ROOT / "activation_words.txt")
        rule = next(r for r in rules if r.word == "help")
        system = build_system_prompt(
            global_prompt="You are a bot.",
            personality="Be terse.",
            personality_name="Staff Engineer",
            rule=rule,
        )
        self.assertIn("Be terse.", system)
        self.assertIn("step-by-step", system.lower())
        messages = build_messages(
            system_prompt=system,
            history=[ChatTurn("user", "prior question"), ChatTurn("assistant", "prior answer")],
            user_text="set up nginx",
            rule=rule,
        )
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "set up nginx")
        self.assertEqual(messages[0]["content"], system)

    def test_split_message(self) -> None:
        long = "\n".join(f"line {i}" for i in range(1000))
        chunks = split_message(long, limit=200)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))


if __name__ == "__main__":
    unittest.main()
