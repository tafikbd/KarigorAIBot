# Owner-only Telegram Coding & Research Agent (Groq)

## Setup
Termux:

    pkg update && pkg install python python-pillow
    pip install "httpx>=0.27,<1"

Linux:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt

Then:

    cp .env.example .env    # fill TELEGRAM_BOT_TOKEN, GROQ_API_KEY, OWNER_ID
    chmod 600 .env
    python -m unittest discover -s tests -v
    python bot.py

On Termux run `termux-wake-lock` first and disable battery optimisation for long jobs.
Run only one copy of the bot per token.

## Commands
/start /help, /run, /deep, /status, /resume <id>, /files, /stop, /reset, /pdf-smoke
(also /pdf_smoke). Plain text is a quick task; it becomes a durable job after 5 steps.

## Tiers
| Tier | What |
|---|---|
| Auto | ls, pwd, cat, head, tail, wc, grep with read-only flags |
| Notify | writing files and PDFs in the workspace (snapshotted first) |
| Approve | every other program, and every URL fetch |
| Never | shells, sudo, shell operators, paths outside the workspace, .env, etc. |

Approvals are single-use, expire after 10 minutes, and are bound to the owner, argv,
folder, timeout and file hashes (all workspace .py files for python/pytest).

## Limits you should know
- **The sandbox is not OS isolation.** Auto commands and file tools are confined.
  A program you approve runs with your user's full rights and can read `.env`.
  Read code before approving it. For real isolation use a separate user or container.
- Files created by an approved program are not registered or snapshotted.
- "Research" means fetching https pages that you approve. There is no search engine.
- Jobs run one shift at a time and survive restarts, but only while the process runs.
- Bangla PDFs: Chromium gives selectable text. The Pillow fallback makes image pages
  (not selectable) and needs libraqm plus a Bangla font. If it fails, put
  NotoSansBengali-Regular.ttf in `fonts/` or set `BANGLA_FONT`. The .html copy is in `out/`.
- Groq free-tier rate limits are low. Lower CONTEXT_CHARS / MAX_OUTPUT_TOKENS on HTTP 413.

## Data
`data/agent.db` (history, tasks, approvals, artifact registry), `workspace/`
(src, notes, sources, out, tmp), `workspace/.snapshots/` (pre-edit backups),
`workspace/notes/handoff-<id>.md` (living task file).

## Agents
/menu shows buttons: coder, researcher, planner, writer, fixer, reviewer, and a team mode that runs
planner → researcher (3 rounds) → coder → fixer → reviewer. Web search and reasoning depth need an
`openai/gpt-oss-*` model. Team mode uses many tokens; on HTTP 413/429 set
CONTEXT_CHARS=8000 and MAX_OUTPUT_TOKENS=3000.

## More
Voice notes, screenshots, ZIP upload/export, /undo, /remember, /watch, /team.
Optional `.env` keys: GITHUB_TOKEN (fine-grained, only the needed repo), DEPLOY_HOOK_URL,
BACKUP_MODEL, VISION_MODEL. /push opens a pull request on a new branch; it does not push deletions.
