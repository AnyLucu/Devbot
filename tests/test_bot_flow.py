"""Async tests for the upgraded Telegram chatbot flow, memory, cleanup, and group context."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from telegram.error import BadRequest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import (
    ANONYMOUS_ADMIN_ID,
    SHUTDOWN_MESSAGE,
    STARTUP_MESSAGE,
    BotState,
    change_callback,
    change_command,
    del_command,
    handle_chat_member,
    handle_message,
    handle_sticker,
    img_command,
    local_command,
    magic_command,
    on_startup,
    on_stop,
    qwen_command,
    reload_command,
    reply_command,
    reset_command,
    send_reply,
    start_command,
    status_command,
    usage_command,
    words_command,
)
from config import Settings
from llm import EchoBackend, clean_response


class FakeMessage:
    def __init__(self, text: str, reply_to_message=None, *, fail_reply: bool = False) -> None:
        self.text = text
        self.reply_to_message = reply_to_message
        self.replies: list[tuple[str, dict]] = []
        self._fail_reply = fail_reply
        self._bot = None

    def get_bot(self):
        return self._bot

    async def reply_text(self, text: str, **kwargs) -> None:
        if self._fail_reply:
            raise BadRequest("Message to reply not found")
        self.replies.append((text, kwargs))


class FakeBot:
    id = 42
    username = "CuteBot"
    can_read_all_group_messages = True

    def __init__(self) -> None:
        self.actions: list[dict] = []
        self.sent: list[tuple[int, str]] = []
        self.commands: list = []

    async def send_chat_action(self, **kwargs) -> None:
        self.actions.append(kwargs)

    async def send_message(self, chat_id: int, text: str, **kwargs) -> None:
        self.sent.append((chat_id, text))

    async def set_my_commands(self, commands) -> None:
        self.commands = list(commands)


class FakeContext:
    def __init__(self, state: BotState, bot: FakeBot, args: list[str] | None = None) -> None:
        self.application = SimpleNamespace(bot_data={"state": state})
        self.bot = bot
        self.args = args or []


def make_state(
    tmp: Path,
    *,
    allowed_chat_ids: frozenset[int] = frozenset(),
    personalities_file: Path | None = None,
    system_prompt_file: Path | None = None,
) -> BotState:
    settings = Settings(
        bot_token="123456:dummy",
        model_path=tmp / "unused.gguf",
        activation_words_file=ROOT / "activation_words.txt",
        personalities_file=personalities_file or ROOT / "personalities.txt",
        system_prompt_file=system_prompt_file or ROOT / "system_prompt.txt",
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
        allowed_chat_ids=allowed_chat_ids,
    )
    return BotState.load(settings, dry_run=True)


def make_update(
    msg: FakeMessage,
    chat_id: int = -100,
    chat_type: str = "private",
    is_bot: bool = False,
    first_name: str = "Alice",
    user_id: int = 7,
):
    return SimpleNamespace(
        effective_message=msg,
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
        effective_user=SimpleNamespace(id=user_id, is_bot=is_bot, first_name=first_name),
    )


class BotFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_any_message_triggers_reply_and_persists_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = make_state(tmp_path)
            self.assertIsInstance(state.backend, EchoBackend)
            bot = FakeBot()
            msg = FakeMessage("hi! how are you today?")
            await handle_message(make_update(msg), FakeContext(state, bot))
            self.assertGreaterEqual(len(bot.actions), 1)
            self.assertEqual(len(msg.replies), 1)
            self.assertIn("dry-run", msg.replies[0][0])
            self.assertNotIn("parse_mode", msg.replies[0][1])

            # History persists across restarts.
            reloaded = make_state(tmp_path)
            history = reloaded.get_history(-100)
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0].text, "hi! how are you today?")

    async def test_bot_messages_and_disallowed_chats_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp), allowed_chat_ids=frozenset({999}))
            bot = FakeBot()
            msg = FakeMessage("hello")
            await handle_message(make_update(msg, chat_id=-100), FakeContext(state, bot))
            await reload_command(make_update(msg, chat_id=-100), FakeContext(state, bot))
            await change_command(make_update(msg, chat_id=-100), FakeContext(state, bot))
            await status_command(make_update(msg, chat_id=-100), FakeContext(state, bot))
            self.assertEqual(msg.replies, [])
            self.assertEqual(bot.actions, [])

            state_open = make_state(Path(tmp))
            msg2 = FakeMessage("beep boop")
            await handle_message(make_update(msg2, is_bot=True), FakeContext(state_open, bot))
            self.assertEqual(msg2.replies, [])

    async def test_start_status_and_reset_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = make_state(tmp_path)
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            start_msg = FakeMessage("/start")
            await start_command(make_update(start_msg), ctx)
            self.assertEqual(len(start_msg.replies), 1)

            await handle_message(make_update(FakeMessage("miss you")), ctx)
            status_msg = FakeMessage("/status")
            await status_command(make_update(status_msg), ctx)
            self.assertIn("Memory: 2/8 messages", status_msg.replies[0][0])

            reset_msg = FakeMessage("/reset")
            await reset_command(make_update(reset_msg), ctx)
            self.assertEqual(len(reset_msg.replies), 1)
            self.assertEqual(len(state.get_history(-100)), 0)
            self.assertEqual(len(make_state(tmp_path).get_history(-100)), 0)

    async def test_change_command_and_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_file = tmp_path / "personalities.txt"
            p_file.write_text(
                "=== Sweetie ===\nBe super sweet.\n\n=== Tsundere ===\nBe playful and shy.\n",
                encoding="utf-8",
            )
            state = make_state(tmp_path, personalities_file=p_file)
            bot = FakeBot()

            list_msg = FakeMessage("/change")
            await change_command(make_update(list_msg), FakeContext(state, bot))
            buttons = [
                btn
                for row in list_msg.replies[0][1]["reply_markup"].inline_keyboard
                for btn in row
            ]
            self.assertEqual([b.callback_data for b in buttons], ["change:1", "change:2"])

            answered = []
            edited = []

            async def _answer(*args, **kwargs):
                answered.append((args, kwargs))

            async def _edit(text, **kwargs):
                edited.append((text, kwargs))

            cb_update = SimpleNamespace(
                callback_query=SimpleNamespace(
                    data="change:2", answer=_answer, edit_message_text=_edit
                ),
                effective_chat=SimpleNamespace(id=-100, type="private"),
                effective_user=SimpleNamespace(id=7, is_bot=False),
            )
            await handle_message(make_update(FakeMessage("hello")), FakeContext(state, bot))
            self.assertEqual(len(state.get_history(-100)), 2)

            await change_callback(cb_update, FakeContext(state, bot))
            self.assertEqual(state.store.get(-100), "Tsundere")
            self.assertEqual(len(state.get_history(-100)), 0)
            self.assertEqual(len(answered), 1)
            self.assertIn("Tsundere", edited[0][0])

            await handle_message(make_update(FakeMessage("hi again")), FakeContext(state, bot))
            self.assertEqual(len(state.get_history(-100)), 2)

            arg_msg = FakeMessage("/change 1")
            await change_command(make_update(arg_msg), FakeContext(state, bot, args=["1"]))
            self.assertEqual(state.store.get(-100), "Sweetie")
            self.assertEqual(len(state.get_history(-100)), 0)
            self.assertIn("Sweetie", arg_msg.replies[0][0])

    async def test_reload_updates_prompt_and_personalities_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_file = tmp_path / "personalities.txt"
            s_file = tmp_path / "system_prompt.txt"
            p_file.write_text("=== Alpha ===\nFirst prompt.\n", encoding="utf-8")
            s_file.write_text("Base prompt v1.", encoding="utf-8")
            state = make_state(tmp_path, personalities_file=p_file, system_prompt_file=s_file)
            bot = FakeBot()

            p_file.write_text(
                "=== Alpha ===\nFirst prompt.\n\n=== Beta ===\nSecond prompt.\n",
                encoding="utf-8",
            )
            s_file.write_text("Base prompt v2.", encoding="utf-8")

            ok_msg = FakeMessage("/reload")
            await reload_command(make_update(ok_msg), FakeContext(state, bot))
            self.assertIn("2 personalities", ok_msg.replies[0][0])
            self.assertEqual(state.system_prompt, "Base prompt v2.")
            self.assertEqual(state.store.names(), ["Alpha", "Beta"])

            p_file.write_text("=== Empty ===\n", encoding="utf-8")
            s_file.write_text("Base prompt v3.", encoding="utf-8")
            bad_msg = FakeMessage("/reload")
            await reload_command(make_update(bad_msg), FakeContext(state, bot))
            self.assertIn("failed", bad_msg.replies[0][0].lower())
            self.assertEqual(state.system_prompt, "Base prompt v2.")
            self.assertEqual(state.store.names(), ["Alpha", "Beta"])

            # Non-admin @anylucu_alt is allowed to /reload in groups.
            class NonAdminBot(FakeBot):
                async def get_chat_member(self, chat_id: int, user_id: int):
                    return SimpleNamespace(status="member")

            non_admin_bot = NonAdminBot()
            alt_msg = FakeMessage("/reload")
            alt_update = SimpleNamespace(
                effective_message=alt_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="AnyLucu_Alt"),
            )
            p_file.write_text("=== Alpha ===\nFirst prompt.\n", encoding="utf-8")
            s_file.write_text("Base prompt v4.", encoding="utf-8")
            await reload_command(alt_update, FakeContext(state, non_admin_bot))
            self.assertIn("Reloaded", alt_msg.replies[0][0])

            # Another non-admin is still blocked.
            other_msg = FakeMessage("/reload")
            other_update = SimpleNamespace(
                effective_message=other_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=56, is_bot=False, username="someone_else"),
            )
            await reload_command(other_update, FakeContext(state, non_admin_bot))
            self.assertIn("Only group admins", other_msg.replies[0][0])

    async def test_duplicate_reply_triggers_retry_without_repeating(self) -> None:
        class RepeatingBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, messages, max_tokens, temperature):
                self.calls += 1
                if self.calls <= 2:
                    return "I love chatting with you so much! What do you want to talk about today?"
                return "Oh nice! Tell me more about your day, sweetie~"

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.backend = RepeatingBackend()
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            msg1 = FakeMessage("hi")
            await handle_message(make_update(msg1), ctx)
            self.assertIn("I love chatting with you", msg1.replies[0][0])

            msg2 = FakeMessage("good")
            await handle_message(make_update(msg2), ctx)
            self.assertEqual(state.backend.calls, 3)
            self.assertEqual(msg2.replies[0][0], "Oh nice! Tell me more about your day, sweetie~")

    async def test_group_context_ambient_reply_and_mentions(self) -> None:
        captured: list[str] = []

        class CaptureBackend:
            def generate(self, messages, max_tokens, temperature):
                captured.append(messages[-1]["content"])
                return "arre hehe!"

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.backend = CaptureBackend()
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            # Unaddressed chatter is ignored for reply but remembered as ambient context.
            chatter = FakeMessage("let's order momos tonight")
            await handle_message(
                make_update(chatter, chat_type="supergroup", first_name="Riya", user_id=9),
                ctx,
            )
            self.assertEqual(chatter.replies, [])

            # Partial username match is ignored.
            partial = FakeMessage("hey @CuteBotHelper hi")
            await handle_message(make_update(partial, chat_type="group"), ctx)
            self.assertEqual(partial.replies, [])

            # Mention includes ambient context + speaker name and strips @CuteBot.
            mentioned = FakeMessage("@CuteBot what do u think?")
            await handle_message(
                make_update(mentioned, chat_type="supergroup", first_name="Maya", user_id=10),
                ctx,
            )
            self.assertEqual(len(mentioned.replies), 1)
            self.assertIn("Riya: let's order momos tonight", captured[-1])
            self.assertIn("Maya: what do u think?", captured[-1])
            self.assertEqual(state.get_history(-100)[0].text, "Maya: what do u think?")

            # Replying to another user while tagging the bot includes the replied-to line.
            reply_other = FakeMessage(
                "@CuteBot roast him",
                reply_to_message=SimpleNamespace(
                    text="pineapple belongs on pizza",
                    from_user=SimpleNamespace(id=99, first_name="Dev"),
                ),
            )
            await handle_message(
                make_update(reply_other, chat_type="supergroup", first_name="Maya", user_id=10),
                ctx,
            )
            self.assertIn("Replying to Dev: pineapple belongs on pizza", captured[-1])

            # Bare mention still replies with "hi".
            bare = FakeMessage("@cutebot")
            await handle_message(
                make_update(bare, chat_type="supergroup", first_name="Maya", user_id=10),
                ctx,
            )
            self.assertEqual(len(bare.replies), 1)
            self.assertEqual(state.get_history(-100)[-2].text, "Maya: hi")

            # Activation by active personality name (case-insensitive, word boundary).
            by_name = FakeMessage("hey nezuko kya kar rahi ho?")
            await handle_message(
                make_update(by_name, chat_type="supergroup", first_name="Maya", user_id=10),
                ctx,
            )
            self.assertEqual(len(by_name.replies), 1)
            self.assertIn("Maya: hey nezuko kya kar rahi ho?", captured[-1])

            # Partial match on personality name does not trigger.
            partial_name = FakeMessage("nezukosan is cool")
            await handle_message(
                make_update(partial_name, chat_type="supergroup", first_name="Maya", user_id=10),
                ctx,
            )
            self.assertEqual(partial_name.replies, [])

            # Anonymous admin mention works.
            anon_msg = FakeMessage("@CuteBot hi from admin")
            anon_update = SimpleNamespace(
                effective_message=anon_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=ANONYMOUS_ADMIN_ID, is_bot=True, first_name="Group"),
            )
            await handle_message(anon_update, ctx)
            self.assertEqual(len(anon_msg.replies), 1)

    async def test_startup_shutdown_and_commands_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            await handle_message(make_update(FakeMessage("hi"), chat_id=123), ctx)
            self.assertIn(123, state.known_chats)

            reloaded = make_state(Path(tmp))
            app = SimpleNamespace(bot_data={"state": reloaded}, bot=bot)
            await on_startup(app)
            await on_stop(app)
            self.assertGreaterEqual(len(bot.commands), 5)
            self.assertEqual(bot.sent, [(123, STARTUP_MESSAGE), (123, SHUTDOWN_MESSAGE)])

    async def test_send_reply_falls_back_if_original_deleted(self) -> None:
        bot = FakeBot()
        msg = FakeMessage("old", fail_reply=True)
        msg._bot = bot
        update = make_update(msg, chat_id=55)
        await send_reply(update, "still here cutie~")
        self.assertEqual(bot.sent, [(55, "still here cutie~")])

    async def test_dev_activation_words_and_tornado_knowledge(self) -> None:
        captured_systems: list[str] = []

        class CaptureSystemBackend:
            def generate(self, messages, max_tokens, temperature):
                captured_systems.append(messages[0]["content"])
                return "Patch init_boot.img, not boot.img~"

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.backend = CaptureSystemBackend()
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            self.assertIn("tornado", state.knowledge.lower())
            self.assertIn("mt6835", state.knowledge.lower())

            # Generic dev word mid-sentence does NOT trigger in groups.
            mid_help = FakeMessage("someone help me pick wallpaper")
            await handle_message(make_update(mid_help, chat_type="supergroup"), ctx)
            self.assertEqual(mid_help.replies, [])

            # Device/kernel URL alone does NOT trigger mid-URL.
            url_msg = FakeMessage("check https://github.com/mt6835-devs/android_kernel_xiaomi_mt6835")
            await handle_message(make_update(url_msg, chat_type="supergroup"), ctx)
            self.assertEqual(url_msg.replies, [])

            # Kernel/MT6835/init_boot triggers anywhere AND injects tornado knowledge.
            kernel_msg = FakeMessage("yaar init_boot patch karun ya boot.img on tornado?")
            await handle_message(make_update(kernel_msg, chat_type="supergroup"), ctx)
            self.assertEqual(len(kernel_msg.replies), 1)
            self.assertIn("init_boot.img", captured_systems[-1])
            self.assertIn("Dimensity 6300", captured_systems[-1])

            # Casual personality-name chat does NOT bloat the prompt with hardware knowledge.
            casual_msg = FakeMessage("hey nezuko kya kar rahi ho?")
            await handle_message(make_update(casual_msg, chat_type="supergroup"), ctx)
            self.assertEqual(len(casual_msg.replies), 1)
            self.assertNotIn("Dimensity 6300", captured_systems[-1])

            # Generic dev word at the start of a group message DOES trigger.
            start_debug = FakeMessage("debug this fastboot error: FAILED (remote: not allowed)")
            await handle_message(make_update(start_debug, chat_type="supergroup"), ctx)
            self.assertEqual(len(start_debug.replies), 1)

            # Xiaomi air group (-1003873616040) automatically gets air knowledge.
            air_msg = FakeMessage("mt6835 kernel build kaise karun?")
            await handle_message(
                make_update(air_msg, chat_id=-1003873616040, chat_type="supergroup"), ctx
            )
            self.assertEqual(len(air_msg.replies), 1)
            self.assertIn("Dimensity 6100+", captured_systems[-1])
            self.assertIn("Redmi 13C 5G", captured_systems[-1])

            # Tornado group (-1003969681826) gets tornado knowledge by default.
            tornado_msg = FakeMessage("mt6835 kernel build kaise karun?")
            await handle_message(
                make_update(tornado_msg, chat_id=-1003969681826, chat_type="supergroup"), ctx
            )
            self.assertEqual(len(tornado_msg.replies), 1)
            self.assertIn("Dimensity 6300", captured_systems[-1])

            # Explicit "poco m6" mention switches to air knowledge even outside the air group.
            poco_msg = FakeMessage("poco m6 pe recovery kaise flash karun?")
            await handle_message(make_update(poco_msg, chat_type="supergroup"), ctx)
            self.assertEqual(len(poco_msg.replies), 1)
            self.assertIn("Dimensity 6100+", captured_systems[-1])

            # /words lists activation words.
            words_msg = FakeMessage("/words")
            await words_command(make_update(words_msg), ctx)
            self.assertIn("tornado", words_msg.replies[0][0])
            self.assertIn("init_boot", words_msg.replies[0][0])

    async def test_qwen_and_local_switching(self) -> None:
        class FakeQwenBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, messages, max_tokens, temperature):
                self.calls += 1
                return "arre hehe from qwen!"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = make_state(tmp_path)
            bot = FakeBot()

            # Without Groq configured, /qwen gives a clear message.
            no_key_msg = FakeMessage("/qwen")
            await qwen_command(make_update(no_key_msg), FakeContext(state, bot))
            self.assertIn("GROQ_API_KEY", no_key_msg.replies[0][0])

            # With Groq configured, /qwen switches backend and persists it.
            qwen = FakeQwenBackend()
            state.groq_backend = qwen
            on_msg = FakeMessage("/qwen")
            await qwen_command(make_update(on_msg), FakeContext(state, bot))
            self.assertEqual(state.active_backend_name(-100), "qwen")
            self.assertIn("qwen/qwen3.8-27b", on_msg.replies[0][0])

            chat_msg = FakeMessage("kya kar rahi ho?")
            await handle_message(make_update(chat_msg), FakeContext(state, bot))
            self.assertEqual(qwen.calls, 1)
            self.assertEqual(chat_msg.replies[0][0], "arre hehe from qwen!")

            status_msg = FakeMessage("/status")
            await status_command(make_update(status_msg), FakeContext(state, bot))
            self.assertIn("Groq (qwen/qwen3.8-27b)", status_msg.replies[0][0])

            # Persisted selection survives reload when groq_backend is present.
            reloaded = make_state(tmp_path)
            reloaded.groq_backend = qwen
            self.assertEqual(reloaded.active_backend_name(-100), "qwen")

            # /qwen off and /local switch back to local.
            off_msg = FakeMessage("/qwen off")
            await qwen_command(make_update(off_msg), FakeContext(state, bot, args=["off"]))
            self.assertEqual(state.active_backend_name(-100), "local")

            await qwen_command(make_update(FakeMessage("/qwen")), FakeContext(state, bot))
            self.assertEqual(state.active_backend_name(-100), "qwen")
            local_msg = FakeMessage("/local")
            await local_command(make_update(local_msg), FakeContext(state, bot))
            self.assertEqual(state.active_backend_name(-100), "local")

    async def test_defaults_to_qwen_falls_back_to_local_and_tracks_usage(self) -> None:
        class FailingQwen:
            def __init__(self) -> None:
                self.should_fail = False
                self.last_usage = {}

            def generate(self, messages, max_tokens, temperature):
                if self.should_fail:
                    raise RuntimeError("Groq API error 429: rate limit exceeded")
                self.last_usage = {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "latency_ms": 120,
                    "remaining_requests": "99",
                    "limit_requests": "100",
                    "remaining_tokens": "5000",
                    "limit_tokens": "6000",
                }
                return "arre hehe qwen online!"

        class LocalDummy:
            last_usage = {
                "prompt_tokens": 15,
                "completion_tokens": 8,
                "total_tokens": 23,
                "latency_ms": 450,
            }

            def generate(self, messages, max_tokens, temperature):
                return "local backup reply!"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = make_state(tmp_path)
            qwen = FailingQwen()
            state.groq_backend = qwen
            state.backend = LocalDummy()
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            # Starts on Qwen automatically when Groq is available.
            self.assertEqual(state.active_backend_name(-100), "qwen")
            m1 = FakeMessage("hi")
            await handle_message(make_update(m1), ctx)
            self.assertEqual(m1.replies[0][0], "arre hehe qwen online!")
            self.assertEqual(state.usage["qwen"]["requests"], 1)
            self.assertEqual(state.usage["qwen"]["total_tokens"], 30)

            # When Groq fails (429 / exhausted), falls back to local automatically.
            qwen.should_fail = True
            m2 = FakeMessage("kya haal hai?")
            await handle_message(make_update(m2), ctx)
            self.assertEqual(m2.replies[0][0], "local backup reply!")
            self.assertEqual(state.usage["qwen"]["errors"], 1)
            self.assertEqual(state.usage["qwen"]["fallbacks"], 1)
            self.assertEqual(state.usage["local"]["requests"], 1)
            self.assertEqual(state.usage["local"]["total_tokens"], 23)

            # /usage shows both Groq API and local stats.
            u_msg = FakeMessage("/usage")
            await usage_command(make_update(u_msg), ctx)
            self.assertIn("30 tokens", u_msg.replies[0][0])
            self.assertIn("reqs left 99/100", u_msg.replies[0][0])
            self.assertIn("fallbacks to local: 1", u_msg.replies[0][0])
            self.assertIn("23 tokens", u_msg.replies[0][0])

            # Usage persists across reload.
            reloaded = make_state(tmp_path)
            self.assertEqual(reloaded.usage["qwen"]["total_tokens"], 30)
            self.assertEqual(reloaded.usage["local"]["requests"], 1)

    async def test_magic_command_is_owner_only_and_switches_backend(self) -> None:
        class FakeMagic:
            last_usage = {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18, "latency_ms": 300}

            def generate(self, messages, max_tokens, temperature):
                return "hehe from magic qwen 1.5b! 🌸"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = make_state(tmp_path)
            state.magic_backend = FakeMagic()
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            # Non-owner is blocked even in private chat or admin role.
            other_msg = FakeMessage("/magic")
            other_upd = SimpleNamespace(
                effective_message=other_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=99, is_bot=False, username="random_user"),
            )
            await magic_command(other_upd, ctx)
            self.assertIn("only the owner", other_msg.replies[0][0].lower())
            self.assertNotEqual(state.active_backend_name(-100), "magic")

            # Owner (@anylucu_alt) enables /magic.
            owner_msg = FakeMessage("/magic")
            owner_upd = SimpleNamespace(
                effective_message=owner_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="AnyLucu_Alt"),
            )
            await magic_command(owner_upd, ctx)
            self.assertEqual(state.active_backend_name(-100), "magic")

            reply_msg = FakeMessage("nezuko hi")
            await handle_message(make_update(reply_msg, chat_type="supergroup"), ctx)
            self.assertEqual(reply_msg.replies[0][0], "hehe from magic qwen 1.5b! 🌸")
            self.assertEqual(state.usage["magic"]["requests"], 1)

            # Owner turns /magic off.
            off_msg = FakeMessage("/magic off")
            off_upd = SimpleNamespace(
                effective_message=off_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="anylucu_alt"),
            )
            await magic_command(off_upd, FakeContext(state, bot, args=["off"]))
            self.assertEqual(state.active_backend_name(-100), "local")

    async def test_del_command_owner_only_and_parses_link(self) -> None:
        class DeleteBot(FakeBot):
            def __init__(self) -> None:
                super().__init__()
                self.deleted: list[tuple] = []

            async def delete_message(self, chat_id, message_id):
                self.deleted.append((chat_id, message_id))

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            bot = DeleteBot()

            # Non-owner is blocked.
            bad_msg = FakeMessage("/del https://t.me/tornado_discussions/51537")
            bad_upd = SimpleNamespace(
                effective_message=bad_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=99, is_bot=False, username="stranger"),
            )
            await del_command(
                bad_upd,
                FakeContext(state, bot, args=["https://t.me/tornado_discussions/51537"]),
            )
            self.assertEqual(bot.deleted, [])
            self.assertIn("only the owner", bad_msg.replies[0][0].lower())

            # Owner (@anylucu_alt) can delete by t.me link.
            ok_msg = FakeMessage("/del https://t.me/tornado_discussions/51537")
            ok_upd = SimpleNamespace(
                effective_message=ok_msg,
                effective_chat=SimpleNamespace(id=-100, type="private"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="AnyLucu_Alt"),
            )
            await del_command(
                ok_upd,
                FakeContext(state, bot, args=["https://t.me/tornado_discussions/51537"]),
            )
            self.assertEqual(bot.deleted, [("@tornado_discussions", 51537)])
            self.assertIn("Deleted message 51537", ok_msg.replies[0][0])

    async def test_img_command_sends_photo(self) -> None:
        from unittest.mock import patch
        from image_gen import GeneratedImage

        class PhotoMessage(FakeMessage):
            def __init__(self, text: str) -> None:
                super().__init__(text)
                self.photos: list[tuple[bytes, dict]] = []

            async def reply_photo(self, photo, **kwargs) -> None:
                self.photos.append((photo, kwargs))

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            empty = PhotoMessage("/img")
            await img_command(make_update(empty), ctx)
            self.assertIn("Usage: /img", empty.replies[0][0])

            fake_img = GeneratedImage(data=b"\xff\xd8\xff" + b"0" * 1000, provider="flux-1-schnell", latency_ms=1400)
            ok = PhotoMessage("/img cute cat")
            with patch("bot.generate_image", return_value=fake_img):
                await img_command(make_update(ok), FakeContext(state, bot, args=["cute", "cat"]))
            self.assertEqual(len(ok.photos), 1)
            self.assertIn("1.4s", ok.photos[0][1]["caption"])
            self.assertIn("flux-1-schnell", ok.photos[0][1]["caption"])

    async def test_reply_command_owner_only_and_preserves_text(self) -> None:
        class ReplyBot(FakeBot):
            def __init__(self) -> None:
                super().__init__()
                self.calls: list[dict] = []

            async def send_message(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(message_id=999)

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            bot = ReplyBot()

            # Any user (not just owner) can use /reply.
            user_msg = FakeMessage("/reply https://t.me/air_discussion/73765 hi from member")
            user_upd = SimpleNamespace(
                effective_message=user_msg,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=99, is_bot=False, username="someone"),
            )
            await reply_command(user_upd, FakeContext(state, bot))
            self.assertEqual(
                bot.calls[-1],
                {
                    "chat_id": "@air_discussion",
                    "reply_to_message_id": 73765,
                    "text": "hi from member",
                },
            )

            # Owner replies via t.me link preserving text and newlines.
            ok_msg = FakeMessage("/reply https://t.me/air_discussion/73765 line 1\nline 2")
            ok_upd = SimpleNamespace(
                effective_message=ok_msg,
                effective_chat=SimpleNamespace(id=-100, type="private"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="AnyLucu_Alt"),
            )
            await reply_command(ok_upd, FakeContext(state, bot))
            self.assertEqual(
                bot.calls[-1],
                {
                    "chat_id": "@air_discussion",
                    "reply_to_message_id": 73765,
                    "text": "line 1\nline 2",
                },
            )
            self.assertIn("#999", ok_msg.replies[0][0])

            # Owner replies via numeric message ID in current chat.
            id_msg = FakeMessage("/reply 42 hey cutie")
            id_upd = SimpleNamespace(
                effective_message=id_msg,
                effective_chat=SimpleNamespace(id=-1003873616040, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="anylucu_alt"),
            )
            await reply_command(id_upd, FakeContext(state, bot))
            self.assertEqual(
                bot.calls[-1],
                {
                    "chat_id": -1003873616040,
                    "reply_to_message_id": 42,
                    "text": "hey cutie",
                },
            )

            # Replying directly to a message with `/reply <text>` redirects there & deletes command.
            bot.deleted = []

            async def _delete(chat_id, message_id):
                bot.deleted.append((chat_id, message_id))

            bot.delete_message = _delete
            replied_target = FakeMessage("original text")
            replied_target.message_id = 77
            replied_target.from_user = SimpleNamespace(id=9, first_name="Riya")
            redir_msg = FakeMessage("/reply redirect this text", reply_to_message=replied_target)
            redir_msg.message_id = 78
            redir_upd = SimpleNamespace(
                effective_message=redir_msg,
                effective_chat=SimpleNamespace(id=-1003873616040, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="anylucu_alt"),
            )
            await reply_command(redir_upd, FakeContext(state, bot))
            self.assertEqual(
                bot.calls[-1],
                {
                    "chat_id": -1003873616040,
                    "reply_to_message_id": 77,
                    "text": "redirect this text",
                },
            )
            self.assertEqual(bot.deleted, [(-1003873616040, 78)])

            # Bare `/reply` while replying triggers the bot to reply directly to that message.
            bare_msg = FakeMessage("/reply", reply_to_message=replied_target)
            bare_msg.message_id = 79
            bare_upd = SimpleNamespace(
                effective_message=bare_msg,
                effective_chat=SimpleNamespace(id=-1003873616040, type="supergroup"),
                effective_user=SimpleNamespace(id=55, is_bot=False, username="anylucu_alt"),
            )
            await reply_command(bare_upd, FakeContext(state, bot))
            self.assertEqual(len(replied_target.replies), 1)
            self.assertEqual(bot.deleted[-1], (-1003873616040, 79))

    async def test_sticker_understanding_vision_and_fallback(self) -> None:
        captured_messages: list = []

        class VisionBackend:
            supports_vision = True

            def generate(self, messages, max_tokens, temperature):
                captured_messages.append(messages)
                return "Haha cute sticker! 😂🌸"

        class StickerBot(FakeBot):
            async def get_file(self, file_id: str):
                class _File:
                    file_path = "stickers/cute.webp"

                    async def download_as_bytearray(self):
                        return bytearray(b"RIFFxxxxWEBP")

                return _File()

        sticker = SimpleNamespace(
            file_id="stk_1",
            emoji="🥺",
            set_name="NezukoCute",
            is_animated=False,
            is_video=False,
            thumbnail=None,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.groq_backend = VisionBackend()
            state.set_backend(-100, "qwen")
            bot = StickerBot()
            ctx = FakeContext(state, bot)

            # DM sticker goes to vision model as image_url, history stays compact text.
            msg = FakeMessage("")
            msg.sticker = sticker
            await handle_sticker(make_update(msg, chat_type="private"), ctx)
            self.assertEqual(len(msg.replies), 1)
            last_content = captured_messages[-1][-1]["content"]
            self.assertIsInstance(last_content, list)
            self.assertEqual(last_content[1]["type"], "image_url")
            self.assertTrue(last_content[1]["image_url"]["url"].startswith("data:image/webp;base64,"))
            self.assertNotIn("base64", state.get_history(-100)[0].text)
            self.assertIn("🥺", state.get_history(-100)[0].text)

            # Unaddressed sticker in a group is ignored for reply (stored as ambient).
            grp_msg = FakeMessage("")
            grp_msg.sticker = sticker
            await handle_sticker(make_update(grp_msg, chat_type="supergroup"), ctx)
            self.assertEqual(grp_msg.replies, [])

            # Replying directly to a sticker while mentioning the bot attaches the sticker image.
            reply_to_stk = SimpleNamespace(
                text=None,
                caption=None,
                sticker=sticker,
                from_user=SimpleNamespace(id=99, first_name="Riya"),
            )
            ask_msg = FakeMessage("@CuteBot what is this?", reply_to_message=reply_to_stk)
            await handle_message(make_update(ask_msg, chat_type="supergroup"), ctx)
            self.assertEqual(len(ask_msg.replies), 1)
            self.assertIsInstance(captured_messages[-1][-1]["content"], list)

            # Local backend falls back cleanly to emoji + pack metadata.
            state.set_backend(-100, "local")
            local_msg = FakeMessage("")
            local_msg.sticker = sticker
            await handle_sticker(make_update(local_msg, chat_type="private"), ctx)
            self.assertEqual(len(local_msg.replies), 1)
            self.assertIn("NezukoCute", local_msg.replies[0][0])

    async def test_markinimbot_triggers_and_member_removal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            bot = FakeBot()
            ctx = FakeContext(state, bot)

            # @MarkinimBot posting #fce or #adb gets a teasing personality reply.
            for text in ("#fce", "here is #ADB guide"):
                msg = FakeMessage(text)
                upd = SimpleNamespace(
                    effective_message=msg,
                    effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                    effective_user=SimpleNamespace(id=777, is_bot=True, username="MarkinimBot"),
                )
                await handle_message(upd, ctx)
                self.assertEqual(len(msg.replies), 1)
                self.assertIn("bar bar mangte", msg.replies[0][0])

            # Other messages from @MarkinimBot are still ignored (no bot loop).
            other = FakeMessage("hello world")
            other_upd = SimpleNamespace(
                effective_message=other,
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                effective_user=SimpleNamespace(id=777, is_bot=True, username="MarkinimBot"),
            )
            await handle_message(other_upd, ctx)
            self.assertEqual(other.replies, [])

            # When an admin removes/kicks a user, the bot comments.
            kicked_update = SimpleNamespace(
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                chat_member=SimpleNamespace(
                    chat=SimpleNamespace(id=-100, type="supergroup"),
                    from_user=SimpleNamespace(id=1, first_name="Admin"),
                    old_chat_member=SimpleNamespace(
                        status="member", user=SimpleNamespace(id=88, first_name="Rohan")
                    ),
                    new_chat_member=SimpleNamespace(
                        status="kicked", user=SimpleNamespace(id=88, first_name="Rohan")
                    ),
                ),
            )
            await handle_chat_member(kicked_update, ctx)
            self.assertEqual(len(bot.sent), 1)
            self.assertIn("iss bichare ne kya kar diya", bot.sent[0][1])

            # A user leaving on their own does NOT trigger the removal message.
            left_update = SimpleNamespace(
                effective_chat=SimpleNamespace(id=-100, type="supergroup"),
                chat_member=SimpleNamespace(
                    chat=SimpleNamespace(id=-100, type="supergroup"),
                    from_user=SimpleNamespace(id=89, first_name="Sam"),
                    old_chat_member=SimpleNamespace(
                        status="member", user=SimpleNamespace(id=89, first_name="Sam")
                    ),
                    new_chat_member=SimpleNamespace(
                        status="left", user=SimpleNamespace(id=89, first_name="Sam")
                    ),
                ),
            )
            await handle_chat_member(left_update, ctx)
            self.assertEqual(len(bot.sent), 1)

    def test_clean_response(self) -> None:
        self.assertEqual(clean_response('Nezuko: "arre hehe" <|im_end|>', personality_name="Nezuko"), "arre hehe")
        self.assertEqual(clean_response("<think>internal notes</think> arre hehe"), "arre hehe")
        self.assertEqual(clean_response("Assistant: hiya"), "hiya")
        self.assertEqual(clean_response("so cute 😂😂😂😂😂😂"), "so cute 😂😂")
        self.assertEqual(clean_response("hehe yaar\nhehe yaar"), "hehe yaar")

    async def test_send_reply_sends_plain_text_preserving_special_chars(self) -> None:
        msg = FakeMessage("")
        update = make_update(msg)
        await send_reply(update, r"*blushes* path C:\heart.txt ~")
        self.assertEqual(len(msg.replies), 1)
        self.assertEqual(msg.replies[0][0], r"*blushes* path C:\heart.txt ~")
        self.assertNotIn("parse_mode", msg.replies[0][1])


if __name__ == "__main__":
    unittest.main()
