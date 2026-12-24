# Dev-group Telegram bot (local 100–400M model)

A Telegram bot for a developer group that **only answers when an activation word is used**.
Activation words, their guiding prompts, the global prompt and the switchable personalities
all live in editable `.txt` files — no code changes needed.

Default model: **SmolLM2-360M-Instruct** (360M parameters, GGUF Q4_K_M, ~270 MB),
running locally on CPU via `llama.cpp`. No API key or cloud LLM required.

## Quick start

```bash
cd devgroup-bot
pip install -r requirements.txt
python download_model.py                 # downloads the 360M GGUF into models/
cp .env.example .env                      # set TELEGRAM_BOT_TOKEN from @BotFather
python bot.py
```

On Linux/macOS with prebuilt wheels `pip install` is fast. On Termux/aarch64 it compiles
`llama-cpp-python` from source (requires `cmake` and a C++ compiler; e.g. `pkg install cmake clang`).

To test the bot logic without downloading or loading a model:

```bash
TELEGRAM_BOT_TOKEN=123456:dummy python bot.py --dry-run
```

## How it works

1. A message in the group is checked against `activation_words.txt`.
2. When a word matches, the bot activates the **guidance prompt** defined next to it in that file,
   combines it with `system_prompt.txt` and the currently selected personality from
   `personalities.txt`, adds up to `CONTEXT_MESSAGES` recent group turns, and generates a reply
   with the local GGUF model.
3. Messages without an activation word are ignored (recorded only as chat context), except
   when the bot is `@mentioned` or replied to (`REPLY_TO_MENTION=true`).

### Example

`activation_words.txt` contains:

```
help - provide very detailed instructions: break the task into clear numbered steps, ...
```

A group member writes:

```
help how do I set up systemd for a Python service?
```

The bot responds in the active personality, following the `help` guidance (`system` prompt),
with `how do I set up systemd for a Python service?` as the user request.

## Text files

### `activation_words.txt`

One rule per line: `activation_word - prompt to guide the bot`.
`#` comments and blank lines are ignored; longer words take precedence; matching is
case-insensitive and respects word boundaries.

```
help - provide very detailed instructions: ...
review - perform a thorough code review covering ...
debug - act as a debugging partner: ...
```

Add a new word, save, and send `/reload` in the group (admins only) — no restart needed.

### `personalities.txt`

Multiple `=== Name ===` blocks; each block's body is the personality's system prompt.
The first block is the default for new chats.

```
=== Staff Engineer ===
You are a pragmatic staff software engineer...
=== Grumpy Senior ===
You are a seasoned, slightly grumpy...
```

### `system_prompt.txt`

Global rules applied on top of every personality and activation mode (language, formatting,
no hallucinated commands, etc.).

## Group commands

| Command | Description |
| --- | --- |
| `/change` | Show current personality + inline buttons to switch |
| `/change 3` or `/change Mentor` | Switch personality by number or name (partial names work) |
| `/personalities` | Same list as `/change` |
| `/help` | Usage and all activation words |
| `/status` | Current model, personality, mode and context settings |
| `/reload` | Re-read the `.txt` files (group admins only) |

The selected personality is saved per chat in `state.json`, so it survives restarts.

## Configuration (`.env`)

See `.env.example`. Useful knobs:

- `MODEL_PATH` — any GGUF model; the downloader checks parameter count (100M–400M target)
  and logs a warning if you use something outside that range.
- `MATCH_MODE=start|anywhere` — require the activation word at the start of a message or allow it anywhere.
- `REPLY_TO_MENTION=true|false` — answer when `@mentioned` or replied to.
- `CHANGE_ADMIN_ONLY=true|false` — restrict `/change` to group admins.
- `ALLOWED_CHAT_IDS=-1001234567890` — comma-separated allowlist; empty means any chat.
- `CONTEXT_MESSAGES`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `N_THREADS`, `N_CTX`, `N_GPU_LAYERS`.

To use a different 100–400M model, e.g. the official Q8_0 build (higher quality, ~386 MB):

```bash
python download_model.py \
  --repo HuggingFaceTB/SmolLM2-360M-Instruct-GGUF \
  --file smollm2-360m-instruct-q8_0.gguf \
  --out models/smollm2-360m-instruct-q8_0.gguf
```

Then set `MODEL_PATH` in `.env` (or pass `python bot.py --model ...`).

## Tests

```bash
python -m unittest discover -s tests -v
```
