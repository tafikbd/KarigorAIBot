"""Telegram long-polling control plane (Bot API over httpx)."""
import contextlib
import logging
import os
import queue
import random
import signal
import threading
import traceback
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import agents
import features
from agent import Agent, Groq
from formatting import split_markdown, to_html
from memory import CANCELLABLE, Memory
from tools import APPROVE, NEVER, Denied, Executor, Workspace, classify

BASE = Path(__file__).resolve().parent
log = logging.getLogger("agent-bot")
MAX_FILE = 20 * 1024 * 1024
AGENTS_BUTTON, WORK_BUTTON = "🤖 এজেন্ট বাছুন", "📂 কাজ ও ফাইল"
MENU = {"📊 স্ট্যাটাস": "/status", "📁 ফাইল": "/files", "⏹ থামাও": "/stop", "🆕 নতুন চ্যাট": "/reset"}
COMMANDS = (("menu", "বাটন মেনু"), ("auto", "অটো মোড (৩০ মিনিট)"), ("status", "কাজের অবস্থা"), ("files", "ফাইল তালিকা"),
            ("stop", "সব থামাও"), ("reset", "নতুন চ্যাট"), ("help", "সাহায্য"))
FOLLOW_UPS = {"fix": ("debugger", "Find and fix problems in this work"),
              "review": ("reviewer", "Review this work"),
              "rewrite": ("writer", "Rewrite this answer more clearly")}
HELP = """/menu  agent buttons
/run <command>  run (risky commands ask first)
/deep <goal>  start a durable job
/status  list recent tasks
/resume <id>  continue a paused task
/files  list workspace files
/stop  cancel everything
/reset  clear chat memory
/pdf-smoke  test Bangla PDF
Send text for a quick task, or upload a file (saved to sources/)."""


class TelegramError(RuntimeError):
    pass


def chunks(text, limit=4000):
    """Telegram counts UTF-16 units, so emoji count twice."""
    part, size = [], 0
    for ch in text or " ":
        width = 2 if ord(ch) > 0xFFFF else 1
        if size + width > limit:
            yield "".join(part)
            part, size = [], 0
        part.append(ch)
        size += width
    if part:
        yield "".join(part)


class Telegram:
    def __init__(self, http, token):
        self.http, self.token = http, token
        self.api = f"https://api.telegram.org/bot{token}"

    def call(self, method, *, data=None, files=None, http_timeout=40, **params):
        try:
            if files:
                r = self.http.post(f"{self.api}/{method}", data=data, files=files, timeout=120)
            else:
                r = self.http.post(f"{self.api}/{method}", json=params, timeout=http_timeout)
            body = r.json()
        except Exception as e:  # exception text may contain the token URL
            raise TelegramError(f"{method}: {type(e).__name__}") from None
        if not body.get("ok"):
            raise TelegramError(f"{method}: {body.get('error_code')} {body.get('description')}")
        return body["result"]

    def download(self, file_id):
        info = self.call("getFile", file_id=file_id)
        url = f"https://api.telegram.org/file/bot{self.token}/{info['file_path']}"
        try:
            r = self.http.get(url, timeout=120)
            if r.status_code != 200:
                raise TelegramError(f"download: HTTP {r.status_code}")
            return r.content
        except TelegramError:
            raise
        except Exception as e:
            raise TelegramError(f"download: {type(e).__name__}") from None


class Bot(features.Features):
    def __init__(self, owner_id, telegram, memory, ws, executor, groq, web=None, **limits):
        self.owner, self.tg, self.memory, self.ws, self.executor = int(owner_id), telegram, memory, ws, executor
        self.agent = Agent(memory, ws, executor, groq, self.send, self.ask, self.send_file, web, **limits)
        self.agent.progress = self.progress
        self.agent.handlers = {"push": self.push, "deploy": self.deploy}
        self.approved = queue.Queue()
        self.epoch = 0  # bumped by /stop so queued approved actions are dropped

    # outbound: a Telegram outage must not crash a job
    def send(self, chat, text, markup=None):
        parts = split_markdown(self.executor.scrub(text))
        for i, part in enumerate(parts):
            extra = {"reply_markup": markup} if markup and i == len(parts) - 1 else {}
            try:
                self.tg.call("sendMessage", chat_id=chat, text=to_html(part), parse_mode="HTML", **extra)
            except TelegramError:
                try:  # bad or over-long markup must not lose the answer
                    for plain in chunks(part):
                        self.tg.call("sendMessage", chat_id=chat, text=plain, **extra)
                except TelegramError as e:
                    log.warning("%s", e)

    @contextlib.contextmanager
    def typing(self, chat, every=4):
        """Show "typing..." under the bot's name while working. Telegram drops it after about 5 seconds."""
        done = threading.Event()

        def beat():
            while not done.is_set():
                try:
                    self.tg.call("sendChatAction", http_timeout=10, chat_id=chat, action="typing")
                except TelegramError as e:
                    log.debug("%s", e)
                done.wait(every)

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(2)

    def send_file(self, chat, path):
        try:
            if Path(path).stat().st_size > 49 * 1024 * 1024:
                return self.send(chat, "File is over Telegram's 50 MB bot limit.")
            with open(path, "rb") as f:
                self.tg.call("sendDocument", data={"chat_id": str(chat)},
                             files={"document": (Path(path).name, f)})
        except (TelegramError, OSError) as e:
            log.warning("%s", type(e).__name__)
            self.send(chat, f"Could not send {Path(path).name}; it is saved in the workspace.")

    def ask(self, chat, token, payload):
        if payload["kind"] == "command":
            what = (f"Command (argv): {payload['argv']}\nFolder: {payload['cwd']}\n"
                    f"Timeout: {payload['timeout']}s\nBound file hashes: {len(payload['files'])}")
        elif payload["kind"] == "push":
            what = f"GitHub push: {payload['repo']}\n{payload['title']}\nFiles: {len(payload['files'])}"
        elif payload["kind"] == "deploy":
            what = "Deploy the app"
        else:
            what = f"Fetch: {payload['url']}"
        buttons = {"inline_keyboard": [[{"text": "✅ Approve", "callback_data": f"ap:{token}"},
                                        {"text": "❌ Reject", "callback_data": f"rj:{token}"}]]}
        self.send(chat, f"Approval needed (one use, {self.agent.approval_ttl}s)\n{what}", buttons)

    def agent_name(self):
        name = self.memory.get("agent", "coder")
        return name if name in agents.MENU_AGENTS else "coder"  # also retires a saved "team" choice

    def menu(self, chat):
        """Two big buttons under the text box; each opens its choices in the chat."""
        self.send(chat, f"## Karigor AI\nএখন সক্রিয়: **{agents.label(self.agent_name())}**\nকাজটা লিখে পাঠান।",
                  {"keyboard": [[{"text": AGENTS_BUTTON}, {"text": WORK_BUTTON}]],
                   "resize_keyboard": True, "is_persistent": True})

    def agent_menu(self, chat):
        now = self.agent_name()
        buttons = [{"text": ("🟢 " if n == now else "") + agents.label(n), "callback_data": f"ag:{n}"}
                   for n in agents.MENU_AGENTS]
        rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
        self.send(chat, "কোন এজেন্ট কাজ করবে?", {"inline_keyboard": rows})

    def work_menu(self, chat):
        rows = [[{"text": t, "callback_data": f"m:{c[1:]}"} for t, c in list(MENU.items())[i:i + 2]]
                for i in (0, 2)]
        rows.append([{"text": t, "callback_data": f"rd:{k}"} for k, (t, _) in features.READY.items()])
        rows.append([{"text": "↩️ Undo", "callback_data": "m:undo"}, {"text": "🗜 ZIP নাও", "callback_data": "m:zip"}])
        self.send(chat, "কী দেখতে চান?", {"inline_keyboard": rows})

    def answered(self, task, answer):
        self.memory.set("waiting", "")
        self.memory.add(task["id"], "decision", f"Owner answered: {answer[:500]}. Do not ask again.")
        self.memory.update_task(task["id"], status="queued", mode="job",
                                step_budget=task["steps_used"] + self.agent.job_steps)

    def reply_to_question(self, text):
        """A typed or spoken reply answers the pending question instead of starting a new task."""
        number = self.memory.get("waiting")
        task = self.memory.task(int(number)) if number else None
        if not task or task["status"] != "paused":
            return False
        self.answered(task, text)
        return True

    def progress(self, task, text):
        key = f"progress:{task['id']}"
        message_id = self.memory.get(key)
        try:
            if message_id:
                self.tg.call("editMessageText", chat_id=task["chat"], message_id=int(message_id),
                             text=to_html(text), parse_mode="HTML")
                return
        except TelegramError:
            pass
        try:
            sent = self.tg.call("sendMessage", chat_id=task["chat"], text=to_html(text), parse_mode="HTML")
            if sent.get("message_id"):
                self.memory.set(key, sent["message_id"])
        except TelegramError as e:
            log.warning("%s", e)

    def start_task(self, chat, goal, agent=None, mode="fast"):
        prefix = self.memory.get("prefix")
        if prefix:
            goal = f"{prefix} {goal}"
            self.memory.set("prefix", "")
        agent = agent or self.agent_name()
        if agent == "team":
            mode = "job"
        task_id = self.agent.submit(self.owner, chat, goal, mode, agent)
        self.progress({"id": task_id, "chat": chat}, f"⏳ **{agents.label(agent)}** ভাবছে… (Task {task_id})")
        return task_id

    def is_owner(self, user, chat):
        return (isinstance(user, dict) and user.get("id") == self.owner
                and isinstance(chat, dict) and chat.get("type") == "private")

    def handle(self, update):
        if "callback_query" in update:
            return self.callback(update["callback_query"])
        msg = update.get("message")
        if not msg:
            return
        chat = msg.get("chat", {})
        if not self.is_owner(msg.get("from"), chat):
            if chat.get("type") == "private":
                self.send(chat["id"], "Not authorized.")
            return
        cid = chat["id"]
        if "voice" in msg or "photo" in msg:
            with self.typing(cid):
                return self.media(cid, msg)
        if "document" in msg:
            return self.upload(cid, msg["document"], msg.get("caption", ""))
        text = (msg.get("text") or "").strip()
        if not text:
            return
        if text == AGENTS_BUTTON:
            return self.agent_menu(cid)
        if text == WORK_BUTTON:
            return self.work_menu(cid)
        if not text.startswith("/"):
            if self.reply_to_question(text):
                return
            self.start_task(cid, text)
            return
        words = text.split(maxsplit=1)
        cmd = words[0].split("@")[0].lower()
        arg = words[1].strip() if len(words) > 1 else ""
        if cmd in ("/start", "/menu"):
            self.menu(cid)
        elif cmd == "/help":
            self.send(cid, HELP + features.HELP)
        elif self.extra_command(cid, cmd, arg):
            return
        elif cmd == "/reset":
            self.memory.reset(self.owner)
            self.send(cid, "Chat memory cleared. Files and task ledger are kept.")
        elif cmd == "/files":
            files = self.ws.files()
            self.send(cid, "\n".join(files) if files else "Workspace is empty.")
        elif cmd == "/deep" and arg:
            self.start_task(cid, arg, mode="job")
        elif cmd == "/run" and arg:
            self.run_command(cid, arg)
        elif cmd == "/status":
            rows = self.memory.all("SELECT * FROM tasks ORDER BY id DESC LIMIT 8")
            self.send(cid, "\n".join(f"#{t['id']} {self.describe(t)} · ধাপ {t['steps_used']}\n"
                                     f"{' '.join(t['goal'].split())[:50]}" for t in rows) or "কোনো টাস্ক নেই।")
        elif cmd == "/resume" and arg.isdigit():
            self.resume(cid, int(arg))
        elif cmd == "/stop":
            self.stop(cid)
        elif cmd in ("/pdf-smoke", "/pdf_smoke"):
            self.pdf_smoke(cid)
        else:
            self.send(cid, HELP)

    def describe(self, task):
        if task["status"] == "paused":
            retry = self.memory.get(f"retry:{task['id']}")
            if retry:
                minutes = max(1, round((float(retry) - time.time()) / 60))
                return f"⏸ Groq লিমিট, প্রায় {minutes} মিনিট পর চলবে"
            if self.memory.get("waiting") == str(task["id"]):
                return "❓ আপনার উত্তরের অপেক্ষায়"
            return f"⏸ থেমে আছে (/resume {task['id']})"
        return {"queued": "🕒 লাইনে", "running": "⚙️ চলছে", "waiting_approval": "🔐 Approve-এর অপেক্ষায়",
                "done": "✅ শেষ", "failed": "❌ সমস্যা", "stopped": "⏹ থামানো"}.get(task["status"], task["status"])

    def run_command(self, chat, command):
        tier, argv, reason = classify(command, self.ws)
        if tier == NEVER:
            return self.send(chat, f"Blocked: {reason}")
        payload = {"kind": "command", "argv": argv, "cwd": str(self.ws.root),
                   "timeout": self.agent.cmd_timeout, "files": self.ws.code_hashes(argv)}
        if tier == APPROVE:
            return self.agent.request(self.owner, chat, None, payload)
        self.approved.put((self.epoch, {"task": None, "chat": chat, "payload": payload}))

    def callback(self, query):
        chat = (query.get("message") or {}).get("chat", {})
        if not self.is_owner(query.get("from"), chat):
            return self.answer(query, "Not authorized.")
        action, _, token = (query.get("data") or "").partition(":")
        if action == "ag" and token in agents.MENU_AGENTS:
            self.memory.set("agent", token)
            self.answer(query, f"{agents.label(token)} সক্রিয়")
            return self.menu(chat["id"])
        if action == "m":
            self.answer(query, "OK")
            if token == "menu":
                return self.menu(chat["id"])
            if token in ("status", "files", "stop", "reset", "undo", "zip"):
                return self.handle({"message": {"from": query["from"], "chat": chat, "text": "/" + token}})
            return
        if action == "do":
            kind, _, number = token.partition(":")
            old = self.memory.task(int(number)) if number.isdigit() else None
            if kind not in FOLLOW_UPS or not old:
                return self.answer(query, "Unknown button.")
            self.answer(query, "শুরু হচ্ছে")
            agent, what = FOLLOW_UPS[kind]
            files = sorted({d for _, d in self.memory.checkpoints(old["id"], "file")})
            goal = (f"{what}.\nOriginal request: {old['goal'][:1200]}\nFiles: {', '.join(files) or 'none'}\n"
                    f"Previous answer:\n{old['summary'][:2000]}")
            return self.start_task(chat["id"], goal, agent)
        if action == "rd" and token in features.READY:
            self.memory.set("prefix", features.READY[token][1])
            self.answer(query, "OK")
            return self.send(chat["id"], "বিস্তারিত লিখে পাঠান।")
        if action == "an":
            number, _, index = token.partition(":")
            task = self.memory.task(int(number)) if number.isdigit() else None
            asked = self.memory.checkpoints(task["id"], "question") if task else []
            if not asked or self.memory.get("waiting") != number or task["status"] != "paused" or not index.isdigit() or int(index) >= len(asked[-1][1]):
                return self.answer(query, "আর প্রযোজ্য না।")
            choice = asked[-1][1][int(index)]
            self.answered(task, choice)
            self.answer(query, "ঠিক আছে, শুরু করছি")
            self.clear_buttons(query)
            return self.send(chat["id"], f"✅ আপনার উত্তর: {choice}\nকাজ চালিয়ে যাচ্ছি।")
        if action not in ("ap", "rj"):
            return self.answer(query, "Unknown button.")
        row, error = self.memory.consume_approval(token, self.owner, action == "ap")
        if error:
            return self.answer(query, error)
        if action == "ap":
            self.approved.put((self.epoch, row))
            self.answer(query, "Approved.")
        else:
            self.agent.reject(row)
            self.answer(query, "Rejected.")
        self.clear_buttons(query)

    def clear_buttons(self, query):
        try:
            self.tg.call("editMessageReplyMarkup", chat_id=query["message"]["chat"]["id"],
                         message_id=query["message"]["message_id"], reply_markup={"inline_keyboard": []})
        except (TelegramError, KeyError):
            pass

    def answer(self, query, text):
        try:
            self.tg.call("answerCallbackQuery", callback_query_id=query["id"], text=text)
        except TelegramError as e:
            log.warning("%s", e)

    def stop(self, chat):
        self.epoch += 1
        marks = ",".join("?" * len(CANCELLABLE))
        tasks = self.memory.all(f"SELECT id FROM tasks WHERE status IN ({marks})", CANCELLABLE)
        for t in tasks:
            self.memory.update_task(t["id"], status="stopped")
        self.memory.run("UPDATE approvals SET status='rejected' WHERE status='pending'")
        self.executor.kill()
        self.memory.set("auto_until", 0)
        self.memory.run("DELETE FROM kv WHERE key LIKE 'retry:%'")
        self.memory.set("waiting", "")  # or the next message is taken as an answer to a stopped task
        self.memory.set("prefix", "")
        self.send(chat, f"Stopped {len(tasks)} task(s); pending approvals cancelled.")

    def resume(self, chat, task_id):
        t = self.memory.task(task_id)
        if not t or t["status"] not in ("paused", "stopped", "failed"):
            return self.send(chat, "That task cannot be resumed.")
        self.memory.run("DELETE FROM kv WHERE key=?", (f"retry:{task_id}",))
        self.memory.update_task(task_id, force=True, status="queued", mode="job", retries=0,
                                step_budget=t["steps_used"] + self.agent.job_steps,
                                token_budget=t["tokens_used"] + self.agent.token_budget)
        self.send(chat, f"Task {task_id} resumed.")

    def upload(self, chat, doc, caption):
        if doc.get("file_size", 0) > MAX_FILE:
            return self.send(chat, "File is over the 20 MB Bot API download limit.")
        name = Path(str(doc.get("file_name") or "upload.bin").replace("\\", "/")).name
        name = "".join(c for c in name if c.isprintable()).lstrip(".")[-60:] or "upload.bin"
        try:
            content = self.tg.download(doc["file_id"])
            if len(content) > MAX_FILE:
                raise Denied("File too large")
            info = self.ws.write(f"sources/{name}", content)
            if name.lower().endswith(".zip"):
                folder = f"src/{Path(name).stem}"
                count = features.unzip(self.ws, content, folder)
                self.send(chat, f"📦 {count}টা ফাইল {folder}/ ফোল্ডারে খুললাম।")
                caption = f"{caption}\nProject folder: {folder}" if caption.strip() else ""
        except (TelegramError, Denied, OSError, ValueError, features.zipfile.BadZipFile) as e:
            return self.send(chat, f"Upload failed: {e}")
        self.send(chat, f"Saved {info['path']} v{info['version']}\nsha256 {info['sha256']}")
        if caption.strip():
            self.start_task(chat, f"{caption.strip()}\nUploaded file: {info['path']}")

    def pdf_smoke(self, chat):
        sample = ("# বাংলা PDF পরীক্ষা\n\nআমার সোনার বাংলা। যুক্তাক্ষর: ক্ষ, জ্ঞ, ন্দ্র, স্ত্রী।\n\n"
                  "- কি, কে, কৌ (কার চিহ্ন)\n- English and 123 mixed with বাংলা\n")
        try:
            self.ws.write("notes/pdf-smoke.md", sample)
            self.send(chat, self.agent.build_pdf(chat, "notes/pdf-smoke.md", "pdf-smoke", None)
                      + "\nOpen it and check the conjuncts by eye.")
        except Exception as e:
            self.send(chat, f"PDF smoke test failed: {e}")

    # worker
    def work_once(self):
        """One unit of work: an approved action first, otherwise one job shift."""
        for row in self.memory.expire_approvals():
            if row["task"]:
                self.memory.add(row["task"], "blocker", "approval expired")
                self.memory.update_task(row["task"], status="paused")
                self.send(row["chat"], f"Approval expired; task {row['task']} paused. /resume {row['task']}")
        for item in self.memory.all("SELECT key,value FROM kv WHERE key LIKE 'retry:%'"):
            if float(item["value"]) <= time.time():
                self.memory.run("DELETE FROM kv WHERE key=?", (item["key"],))
                task = self.memory.task(int(item["key"].split(":")[1]))
                if task and task["status"] == "paused":
                    self.memory.update_task(task["id"], status="queued")
        try:
            epoch, row = self.approved.get_nowait()
        except queue.Empty:
            task = self.memory.claim_task()
            if not task:
                return False
            try:
                with self.typing(task["chat"]):
                    self.agent.run_shift(task["id"])
            except Exception as e:  # keep the worker alive and the task recoverable
                log.error("task %s failed:\n%s", task["id"], self.executor.scrub(traceback.format_exc()))
                self.memory.update_task(task["id"], status="paused")
                self.send(task["chat"], f"Task {task['id']} paused after {type(e).__name__}.")
            return True
        if epoch == self.epoch:
            with self.typing(row["chat"]):
                self.agent.run_approved(row)
        return True

    def worker(self, stop_event):
        watched = 0.0
        while not stop_event.is_set():
            try:
                if time.monotonic() - watched > 300:
                    watched = time.monotonic()
                    self.check_watch()
                if not self.work_once():
                    stop_event.wait(0.5)
            except Exception as e:
                log.error("worker: %s", type(e).__name__)
                stop_event.wait(2)

    def poll_once(self):
        offset = int(self.memory.get("offset", 0))
        # "timeout" here is Telegram's long-poll seconds; the HTTP timeout must be longer
        updates = self.tg.call("getUpdates", http_timeout=40, timeout=25, offset=offset,
                               allowed_updates=["message", "callback_query"])
        for u in updates:
            self.memory.set("offset", u["update_id"] + 1)  # at-most-once: never replay a command
            try:
                self.handle(u)
            except Exception as e:
                log.error("update failed: %s", type(e).__name__)


class Health(BaseHTTPRequestHandler):
    """Answers "ok" so hosts that require an open port (Render Web Service) stay happy."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(b"ok")

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


def start_health_server(port):
    server = ThreadingHTTPServer(("0.0.0.0", port), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def load_env(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def on_sigterm(signum, frame):
    """Render sends SIGTERM on every deploy; break out of the long poll and shut down cleanly."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    import httpx  # imported here so unit tests run without network packages

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs contain the bot token
    load_env(BASE / ".env")
    token, key = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("GROQ_API_KEY", "")
    owner = os.environ.get("OWNER_ID", "")
    if not token or not key or not owner.isdigit() or int(owner) <= 0:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN, GROQ_API_KEY and a numeric OWNER_ID in .env")
    root = Path(os.environ.get("WORKSPACE_DIR") or BASE / "workspace").resolve()
    data = Path(os.environ.get("DATA_DIR") or BASE / "data").resolve()
    if data.is_relative_to(root) or BASE.is_relative_to(root):
        raise SystemExit("WORKSPACE_DIR must not contain DATA_DIR or the bot's own code")
    memory = Memory(data / "agent.db")
    interrupted = memory.recover()
    ws = Workspace(root, memory)
    http = httpx.Client()
    groq = Groq(http, key, os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b",
                os.environ.get("GROQ_BASE_URL") or "https://api.groq.com/openai/v1",
                max_output=int(os.environ.get("MAX_OUTPUT_TOKENS", 4000)),
                tpm=int(os.environ.get("GROQ_TPM", 8000)),
                backup=os.environ.get("BACKUP_MODEL") or "openai/gpt-oss-20b")
    bot = Bot(owner, Telegram(http, token), memory, ws, Executor(ws, (token, key, os.environ.get("GITHUB_TOKEN"), os.environ.get("DEPLOY_HOOK_URL"))), groq, web=http,
              job_steps=int(os.environ.get("JOB_STEPS", 150)),
              token_budget=int(os.environ.get("TOKEN_BUDGET", 1500000)),
              context_chars=int(os.environ.get("CONTEXT_CHARS", 12000)),
              cmd_timeout=int(os.environ.get("CMD_TIMEOUT", 120)))
    signal.signal(signal.SIGTERM, on_sigterm)
    server = None
    if os.environ.get("PORT"):
        server = start_health_server(int(os.environ["PORT"]))
    stop_event = threading.Event()
    thread = threading.Thread(target=bot.worker, args=(stop_event,), daemon=True)
    thread.start()
    try:  # fills Telegram's own menu button next to the text box
        bot.tg.call("setMyCommands", commands=[{"command": c, "description": d} for c, d in COMMANDS])
    except TelegramError as e:
        log.warning("%s", e)
    try:  # a leftover webhook also causes 409 on getUpdates
        bot.tg.call("deleteWebhook")
    except TelegramError as e:
        log.warning("%s", e)
    if interrupted:
        ids = ", ".join(f"#{i}" for i in interrupted)
        bot.send(bot.owner, f"♻️ রিস্টার্ট হয়েছে। অসমাপ্ত টাস্ক থামিয়ে রেখেছি: {ids}। চালাতে /resume <id>, বাতিল করতে /stop")
    log.info("Polling started")
    delay = 1
    try:
        while True:
            try:
                bot.poll_once()
                delay = 1
            except TelegramError as e:
                msg = str(e)
                wait = max(delay, 10) + random.random() * 3 if "409" in msg else delay
                log.warning("%s; retry in %.0fs", e, wait)
                time.sleep(wait)
                delay = min(60, max(delay * 2, wait))
    except KeyboardInterrupt:
        log.info("Shutting down")
    finally:
        stop_event.set()
        bot.executor.kill()
        try:  # confirm handled updates so the next instance does not receive them again
            bot.tg.call("getUpdates", offset=int(memory.get("offset", 0)), timeout=0, limit=1, http_timeout=5)
        except TelegramError:
            pass
        thread.join(5)
        if server:
            server.shutdown()


if __name__ == "__main__":
    main()
