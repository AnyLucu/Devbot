# AnyLucu Telegram Bot (`tornado` & `air` MT6835)

A cute, Hinglish-friendly Telegram chatbot built for the **Xiaomi MT6835** groups (**`tornado`**: Redmi 15C 5G / 15R 5G / 17C 5G / POCO C85 5G, and **`air`**: Redmi 13C 5G / 13R 5G / POCO M6 5G) as well as DMs.

- **Default brain:** **Groq `qwen/qwen3.8-27b`** (fast, Hinglish-capable, native sticker vision!) with automatic **`429` fallback** (`openai/gpt-oss-20b` → `openai/gpt-oss-120b`) and fallback to a local **GGUF model** when running on your PC.
- **Owner-only local backup (`/magic`):** Lazy-loaded **Qwen2.5-1.5B-Instruct (Q4_K_M)** on your PC.
- **Per-group device knowledge:** Automatically routes `tornado` (`knowledge.txt`) vs `air` (`knowledge_air.txt`) facts — and never mixes them during casual chat.
- **Sticker vision:** Understands static `.webp`, video `.webm` (via `ffmpeg`), and animated `.tgs` (thumbnail) stickers on Groq vision; falls back to emoji + pack metadata locally.
- **Fast image generation (`/img`):** Cloudflare Workers AI (`flux-1-schnell`, ~1–2s, optional free key) or **Pollinations.ai** (zero-key default).
- **Telegram-style local web GUI:** Run `python3 gui.py --open` to manage chats, send/reply/delete messages, rewrite drafts in character, switch personalities/backends, view usage, and edit `.txt` files.
- **Render + UptimeRobot ready:** Lightweight `requirements.txt`, `render.yaml`, `Procfile`, and a `0.0.0.0:$PORT` `GET`/`HEAD` health check server (`/`, `/health`, `/healthz`, `/ping`).

---

## Quick start (local)

```bash
pip install -r requirements-local.txt   # core deps + optional llama-cpp-python
cp .env.example .env                    # set TELEGRAM_BOT_TOKEN (and GROQ_API_KEY)
python3 download_model.py               # optional: default SmolLM2-360M local fallback
python3 bot.py
```

Optional owner-only `/magic` model (`Qwen2.5-1.5B-Instruct` Q4_K_M, ~1.06 GB):

```bash
python3 download_model.py \
  --repo Qwen/Qwen2.5-1.5B-Instruct-GGUF \
  --file qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --out models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Offline test mode (no model or API calls needed):

```bash
TELEGRAM_BOT_TOKEN=123456:dummy python3 bot.py --dry-run
```

## Telegram Web Control GUI

```bash
python3 gui.py --open
```

Opens `http://127.0.0.1:8080` (localhost only; pass `--port 8081` to change ports). Supports:
- Viewing known chats and saved `history.json` turns (with `tornado` / `air` badges)
- Replying to a message ID or full `https://t.me/.../12345` link, or deleting a message with **🗑 Delete**
- **✨ Nezuko** button to rewrite a draft in the active personality via Groq before sending
- Switching personality (`state.json`) and backend (`backends.json`) per chat
- Live usage stats (`usage.json`) and editing all `.txt` prompt/knowledge files (with validation for `personalities.txt`)

---

## Commands

| Command | Access | Description |
| --- | --- | --- |
| `/start` | All | Greeting with active personality |
| `/img <prompt>` (`/image`) | All | Generate a photo via Cloudflare FLUX.1-schnell or Pollinations |
| `/reply [link\|id] <text>` | All | Reply to a `t.me` link, message ID, or directly reply to a message (bare `/reply` triggers an AI reply to that message) |
| `/change [name\|number]` | All *(or admins if `CHANGE_ADMIN_ONLY=true`)* | Switch personality with inline buttons |
| `/qwen` / `/qwen off` | All *(or admins if `CHANGE_ADMIN_ONLY=true`)* | Switch chat to Groq `qwen/qwen3.8-27b` (or back) |
| `/local` | All *(or admins if `CHANGE_ADMIN_ONLY=true`)* | Switch chat back to the local GGUF model |
| `/usage` | All | Show Groq API usage, rate-limit remaining, fallbacks, and local/magic stats |
| `/words` | All | List active group trigger words |
| `/reset` | All | Clear chat memory (`history.json` + ambient buffer) |
| `/status` | All | Active personality, model, usage, memory, privacy state, known chats, uptime |
| `/reload` | Admins + `@anylucu_alt` | Atomically reload prompts, personalities, activation words, and both knowledge files |
| `/help` | All | Usage & command summary |
| `/magic` / `/magic off` | `@anylucu_alt` only *(hidden)* | Toggle lazy-loaded local `Qwen2.5-1.5B-Instruct` backup |
| `/del <link\|id>` *(or reply)* | `@anylucu_alt` only *(hidden)* | Delete a message by link, ID, or reply |

---

## Group behavior

- **Private DMs:** Replies to every text message and sticker.
- **Groups / supergroups:** Replies when:
  1. Mentioned with `@botusername` or replied to directly (including anonymous admins).
  2. Message contains the active personality name (`Nezuko`, etc.) or a device/kernel activation word from `activation_words.txt` (`tornado`, `air`, `mt6835`, `kernel`, `kernelsu`, `ksu`, `susfs`, `magisk`, `init_boot`, `vendor_boot`, `vbmeta`, `fastboot`, `bootloop`, `twrp`, `orangefox`, `hyperos`, `logcat`, `dmesg`, etc.).
  3. Message starts with a general dev word (`help`, `explain`, `review`, `debug`, `git`, `docker`, etc.).
  - Unaddressed group messages and stickers are stored in a small rolling ambient buffer (6 lines) so the bot understands context when tagged.
  - `@MarkinimBot` posting `#fce` or `#adb` triggers a personality-matched Hinglish tease.
  - Member removals trigger a personality-matched comment (requires the bot to be a group admin).
  - Sends turning-on / shutting-off messages to known chats (`chats.json`) on startup/shutdown.

> **Telegram note:** For group `@mentions`, activation words, and removal messages to work, disable Group Privacy Mode in `@BotFather` (`/setprivacy` → `Disable`, then re-add the bot to existing groups) or make the bot a group admin.

---

## Editable text files (live via `/reload`)

| File | Purpose |
| --- | --- |
| `system_prompt.txt` | Global role/length/tone guardrails |
| `personalities.txt` | `=== Name ===` blocks (`Nezuko`, `Developer Nezuko`, etc.) |
| `activation_words.txt` | `word - guidance` rules for group triggers |
| `knowledge.txt` | Verified Xiaomi `tornado` (MT6835 / Dimensity 6300) reference |
| `knowledge_air.txt` | Verified Xiaomi `air` (MT6835 / Dimensity 6100+) reference |

---

## Configuration (`.env`)

See [`.env.example`](.env.example). Key variables:

- `TELEGRAM_BOT_TOKEN` — required token from `@BotFather`
- `GROQ_API_KEY` / `GROQ_MODEL` — enables Groq (`qwen/qwen3.8-27b` default, auto-fallback on `429`)
- `DISABLE_LOCAL_MODEL=true` — skip local GGUF loading on low-RAM cloud hosts (Render)
- `MODEL_PATH` / `MAGIC_MODEL_PATH` — local GGUF model paths
- `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` — optional fast (~1–2s) FLUX.1-schnell for `/img`
- `ALLOWED_CHAT_IDS` — optional comma-separated allowlist (empty = all chats)
- `CHANGE_ADMIN_ONLY=true|false` — restrict `/change`, `/qwen`, `/local` to group admins
- `CONTEXT_MESSAGES` (`8`), `MAX_NEW_TOKENS` (`160`), `TEMPERATURE` (`0.7`), `N_THREADS`, `N_CTX`, `N_GPU_LAYERS`

Runtime files (`chats.json`, `history.json`, `state.json`, `backends.json`, `usage.json`), `.env`, and `models/*.gguf` are gitignored.

---

## Deploy on Render + UptimeRobot

1. Push to a GitHub repo (secrets and runtime JSON files stay ignored).
2. On [render.com](https://render.com), create a **Blueprint** or **Web Service** using [`render.yaml`](render.yaml):
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python -u bot.py`
   - **Health Check Path:** `/health`
   - **Env vars:** `TELEGRAM_BOT_TOKEN`, `GROQ_API_KEY`, `DISABLE_LOCAL_MODEL=true` (optional: `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`)
3. Stop your local `python3 bot.py` so two instances don't conflict on Telegram polling.
4. Keep the free tier awake with [UptimeRobot](https://uptimerobot.com): create an **HTTP(s)** monitor pointing at `https://<your-service>.onrender.com/health` every **5 minutes** (supports both `GET` and `HEAD`).

---

## Tests

```bash
python3 -m unittest discover -s tests -v
```
