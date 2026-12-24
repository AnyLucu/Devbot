"""Tests for the Telegram-style web GUI controller and HTTP routes."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import Settings
from gui import GuiController, create_server, parse_telegram_link


def make_settings(tmp: Path) -> Settings:
    p_file = tmp / "personalities.txt"
    p_file.write_text(
        "=== Nezuko ===\nCute hinglish girl.\n\n=== Developer Nezuko ===\nCute dev girl.\n",
        encoding="utf-8",
    )
    s_file = tmp / "system_prompt.txt"
    s_file.write_text("Stay in character.", encoding="utf-8")
    return Settings(
        bot_token="",
        model_path=tmp / "unused.gguf",
        activation_words_file=tmp / "activation_words.txt",
        personalities_file=p_file,
        system_prompt_file=s_file,
        state_file=tmp / "state.json",
        context_messages=8,
        max_new_tokens=160,
        temperature=0.7,
        n_threads=1,
        n_ctx=1024,
        n_gpu_layers=0,
        match_mode="start",
        reply_to_mention=True,
        change_admin_only=False,
        allowed_chat_ids=frozenset(),
        groq_api_key="",
    )


class GuiTests(unittest.TestCase):
    def test_parse_telegram_link(self) -> None:
        self.assertEqual(
            parse_telegram_link("https://t.me/air_discussion/73765"),
            ("@air_discussion", 73765),
        )
        self.assertEqual(
            parse_telegram_link("https://t.me/c/3969681826/51358"),
            ("-1003969681826", 51358),
        )
        self.assertEqual(parse_telegram_link("12345"), (None, 12345))
        self.assertEqual(parse_telegram_link(""), (None, None))

    def test_gui_http_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            controller = GuiController(make_settings(Path(tmp)), data_dir=Path(tmp))
            server = create_server(controller, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Serves HTML UI.
                page = httpx.get(base + "/", timeout=5.0)
                self.assertEqual(page.status_code, 200)
                self.assertIn("AnyLucu Bot", page.text)

                # Returns state JSON with personalities.
                st = httpx.get(base + "/api/state", timeout=5.0)
                self.assertEqual(st.status_code, 200)
                self.assertEqual(st.json()["personalities"], ["Nezuko", "Developer Nezuko"])

                # Switch personality & backend.
                r1 = httpx.post(
                    base + "/api/personality",
                    json={"chat_id": "-1003873616040", "personality": "Developer Nezuko"},
                    timeout=5.0,
                )
                self.assertEqual(r1.status_code, 200)

                r2 = httpx.post(
                    base + "/api/backend",
                    json={"chat_id": "-1003873616040", "backend": "local"},
                    timeout=5.0,
                )
                self.assertEqual(r2.status_code, 200)

                # File editing validates personalities.txt and rejects unknown files.
                bad = httpx.post(
                    base + "/api/file",
                    json={"name": "../.env", "content": "hack"},
                    timeout=5.0,
                )
                self.assertEqual(bad.status_code, 400)

                bad_p = httpx.post(
                    base + "/api/file",
                    json={"name": "personalities.txt", "content": "=== Empty ===\n"},
                    timeout=5.0,
                )
                self.assertEqual(bad_p.status_code, 400)

                # /api/delete parses a t.me link and calls Telegram deleteMessage.
                deleted_calls = []

                def _fake_tg(method, payload=None):
                    deleted_calls.append((method, payload))
                    return True

                controller._tg_call = _fake_tg
                del_res = httpx.post(
                    base + "/api/delete",
                    json={"chat_id": "", "target": "https://t.me/tornado_discussions/51537"},
                    timeout=5.0,
                )
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(
                    deleted_calls,
                    [("deleteMessage", {"chat_id": "@tornado_discussions", "message_id": 51537})],
                )
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
