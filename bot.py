"""Telegram long-polling control plane (Bot API over httpx)."""
import logging
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import Agent, Groq
from memory import ACTIVE, Memory
from tools import APPROVE, NEVER, Denied, Executor, Workspace, classify

BASE = Path(__file__).resolve().parent
log = logging.getLogger("agent-bot")
MAX_FILE = 20 * 1024 * 1024
HELP = """/run <command>  run (risky commands ask first)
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


class Bot:
    def __init__(self, owner_id, telegram, memory, ws, executor, groq, web=None, **limits):
        self.owner, self.tg, self.memory, self.ws, self.executor = int(owner_id), telegram, memory, ws, executor
        self.agent = Agent(memory, ws, executor, groq, self.send, self.ask, self.send_file, web, **limits)
        self.approved = queue.Queue()
        self.epoch = 0  # bumped by /stop so queued approved actions are dropped

    # outbound: a Telegram outage must not crash a job
    def send(self, chat, text, markup=None):
        parts = list(chunks(self.executor.scrub(text)))
        for i, part in enumerate(parts):
            extra = {"reply_markup": markup} if markup and i == len(parts) - 1 else {}
            try:
                self.tg.call("sendMessage", chat_id=chat, text=part, **extra)
            except TelegramError as e:
                log.warning("%s", e)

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
        else:
            what = f"Fetch: {payload['url']}"
        buttons = {"inline_keyboard": [[{"text": "✅ Approve", "callback_data": f"ap:{token}"},
                                        {"text": "❌ Reject", "callback_data": f"rj:{token}"}]]}
        self.send(chat, f"Approval needed (one use, {self.agent.approval_ttl}s)\n{what}", buttons)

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
        if "document" in msg:
            return self.upload(cid, msg["document"], msg.get("caption", ""))
        text = (msg.get("text") or "").strip()
        if not text:
            return
        if not text.startswith("/"):
            self.agent.submit(self.owner, cid, text)
            return
        words = text.split(maxsplit=1)
        cmd = words[0].split("@")[0].lower()
        arg = words[1].strip() if len(words) > 1 else ""
        if cmd in ("/start", "/help"):
            self.send(cid, "Coding & Research Agent ready.\n\n" + HELP)
        elif cmd == "/reset":
            self.memory.reset(self.owner)
            self.send(cid, "Chat memory cleared. Files and task ledger are kept.")
        elif cmd == "/files":
            files = self.ws.files()
            self.send(cid, "\n".join(files) if files else "Workspace is empty.")
        elif cmd == "/deep" and arg:
            task_id = self.agent.submit(self.owner, cid, arg, "job")
            self.send(cid, f"Job {task_id} queued. Handoff: notes/handoff-{task_id}.md")
        elif cmd == "/run" and arg:
            self.run_command(cid, arg)
        elif cmd == "/status":
            rows = self.memory.all("SELECT * FROM tasks ORDER BY id DESC LIMIT 8")
            self.send(cid, "\n".join(f"#{t['id']} {t['status']} {t['steps_used']}/{t['step_budget']} "
                                     f"{t['goal'][:50]}" for t in rows) or "No tasks.")
        elif cmd == "/resume" and arg.isdigit():
            self.resume(cid, int(arg))
        elif cmd == "/stop":
            self.stop(cid)
        elif cmd in ("/pdf-smoke", "/pdf_smoke"):
            self.pdf_smoke(cid)
        else:
            self.send(cid, HELP)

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
        try:
            self.tg.call("editMessageReplyMarkup", chat_id=chat["id"],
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
        marks = ",".join("?" * len(ACTIVE))
        tasks = self.memory.all(f"SELECT id FROM tasks WHERE status IN ({marks})", ACTIVE)
        for t in tasks:
            self.memory.update_task(t["id"], status="stopped")
        self.memory.run("UPDATE approvals SET status='rejected' WHERE status='pending'")
        self.executor.kill()
        self.send(chat, f"Stopped {len(tasks)} task(s); pending approvals cancelled.")

    def resume(self, chat, task_id):
        t = self.memory.task(task_id)
        if not t or t["status"] not in ("paused", "stopped", "failed"):
            return self.send(chat, "That task cannot be resumed.")
        self.memory.update_task(task_id, force=True, status="queued", mode="job",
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
        except (TelegramError, Denied, OSError) as e:
            return self.send(chat, f"Upload failed: {e}")
        self.send(chat, f"Saved {info['path']} v{info['version']}\nsha256 {info['sha256']}")
        if caption.strip():
            self.agent.submit(self.owner, chat, f"{caption.strip()}\nUploaded file: {info['path']}")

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
        try:
            epoch, row = self.approved.get_nowait()
        except queue.Empty:
            task = self.memory.claim_task()
            if not task:
                return False
            try:
                self.agent.run_shift(task["id"])
            except Exception as e:  # keep the worker alive and the task recoverable
                log.error("task %s: %s", task["id"], type(e).__name__)
                self.memory.update_task(task["id"], status="paused")
                self.send(task["chat"], f"Task {task['id']} paused after {type(e).__name__}.")
            return True
        if epoch == self.epoch:
            self.agent.run_approved(row)
        return True

    def worker(self, stop_event):
        while not stop_event.is_set():
            try:
                if not self.work_once():
                    stop_event.wait(0.5)
            except Exception as e:
                log.error("worker: %s", type(e).__name__)
                stop_event.wait(2)

    def poll_once(self):
        offset = int(self.memory.get("offset", 0))
        # "timeout" here is Telegram's long-poll seconds; the HTTP timeout must be longer
        updates = self.tg.call("getUpdates", http_timeout=70, timeout=50, offset=offset,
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
    memory.recover()
    ws = Workspace(root, memory)
    http = httpx.Client()
    groq = Groq(http, key, os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b",
                os.environ.get("GROQ_BASE_URL") or "https://api.groq.com/openai/v1",
                max_output=int(os.environ.get("MAX_OUTPUT_TOKENS", 3000)))
    bot = Bot(owner, Telegram(http, token), memory, ws, Executor(ws, (token, key)), groq, web=http,
              job_steps=int(os.environ.get("JOB_STEPS", 60)),
              token_budget=int(os.environ.get("TOKEN_BUDGET", 400000)),
              context_chars=int(os.environ.get("CONTEXT_CHARS", 8000)),
              cmd_timeout=int(os.environ.get("CMD_TIMEOUT", 120)))
    if os.environ.get("PORT"):
        start_health_server(int(os.environ["PORT"]))
    stop_event = threading.Event()
    thread = threading.Thread(target=bot.worker, args=(stop_event,), daemon=True)
    thread.start()
    log.info("Polling started")
    delay = 1
    try:
        while True:
            try:
                bot.poll_once()
                delay = 1
            except TelegramError as e:
                log.warning("%s; retry in %ss", e, delay)
                time.sleep(delay)
                delay = min(60, delay * 2)
    except KeyboardInterrupt:
        log.info("Shutting down")
    finally:
        stop_event.set()
        bot.executor.kill()


if __name__ == "__main__":
    main()
