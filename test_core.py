"""Offline tests: fake Telegram and Groq HTTP, real SQLite, files and subprocesses."""
import contextlib
import io
import zipfile
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pdf_maker
from agent import Groq, GroqError, compile_context, estimate_tokens
from bot import Bot, Telegram, chunks
import agents
from memory import Memory
from formatting import split_markdown, to_html
from tools import APPROVE, AUTO, NEVER, Denied, Executor, Workspace, check_url, classify, sha256

OWNER = 42
PUBLIC = lambda host, port: [(2, 1, 6, "", ("93.184.216.34", 443))]


class Resp:
    def __init__(self, body=None, status=200, headers=None, content=b""):
        self.body, self.status_code, self.headers, self.content = body, status, headers or {}, content
        self.text = json.dumps(body)

    def json(self):
        return self.body

    def iter_bytes(self):
        yield self.content


class TgHttp:
    def __init__(self):
        self.calls, self.blob = [], b"uploaded data"

    def post(self, url, json=None, data=None, files=None, timeout=None):
        method = url.rsplit("/", 1)[1]
        self.calls.append((method, json or data, files and files["document"][0]))
        result = {"getFile": {"file_path": "x/y"}, "getUpdates": []}.get(method, {})
        return Resp({"ok": True, "result": result})

    def get(self, url, timeout=None):
        return Resp(content=self.blob)

    def texts(self):
        return [p["text"] for m, p, _ in self.calls if m in ("sendMessage", "answerCallbackQuery")]

    def buttons(self):
        for m, p, _ in reversed(self.calls):
            if m == "sendMessage" and "reply_markup" in p:
                return [b["callback_data"] for b in p["reply_markup"]["inline_keyboard"][0]]
        raise AssertionError("no buttons sent")


class GroqHttp:
    def __init__(self):
        self.script, self.requests, self.page = [], [], b"<p>Hello page</p>"

    def post(self, url, json=None, timeout=None, headers=None):
        self.requests.append(json)
        item = self.script.pop(0)
        if callable(item):
            item = item()
        if isinstance(item, Exception):
            raise item
        return item

    @contextlib.contextmanager
    def stream(self, method, url, **kw):
        yield Resp(content=self.page)


def reply(content=None, *calls, tokens=10):
    tool_calls = [{"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                  for i, (n, a) in enumerate(calls)]
    return Resp({"choices": [{"message": {"content": content, "tool_calls": tool_calls}}],
                 "usage": {"total_tokens": tokens}})


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.memory = Memory(self.root / "data" / "agent.db")
        self.ws = Workspace(self.root / "workspace", self.memory)
        self.tg, self.ai = TgHttp(), GroqHttp()
        self.bot = self.make_bot()
        self.memory.set("agent", "coder")

    def make_bot(self, **limits):
        groq = Groq(self.ai, "gsk_secret", "m", sleep=lambda s: None)
        return Bot(OWNER, Telegram(self.tg, "123:tgsecret"), self.memory, self.ws,
                   Executor(self.ws, ("123:tgsecret", "gsk_secret")), groq, web=self.ai,
                   resolver=PUBLIC, **limits)

    def tearDown(self):
        self.memory.db.close()
        self.dir.cleanup()

    def msg(self, text=None, user=OWNER, chat_type="private", **extra):
        m = {"from": {"id": user}, "chat": {"id": user, "type": chat_type}, **extra}
        if text is not None:
            m["text"] = text
        self.bot.handle({"message": m})

    def press(self, data, user=OWNER):
        self.bot.handle({"callback_query": {
            "id": "q", "from": {"id": user}, "data": data,
            "message": {"message_id": 1, "chat": {"id": user, "type": "private"}}}})

    def drain(self):
        for _ in range(50):
            if not self.bot.work_once():
                return
        self.fail("worker did not become idle")

    def said(self):
        return "\n".join(self.tg.texts())


class Access(Base):
    def test_unauthorized_message_and_callback(self):
        self.msg("/run ls", user=7)
        self.msg("do something", user=7)
        self.press("ap:whatever", user=7)
        self.assertEqual(self.tg.texts(), ["Not authorized."] * 3)
        self.assertEqual(self.memory.all("SELECT * FROM tasks"), [])

    def test_owner_in_group_is_ignored(self):
        self.msg("/files", chat_type="group")
        self.assertEqual(self.tg.calls, [])

    def test_malformed_sender(self):
        self.bot.handle({"message": {"chat": {"id": 1, "type": "private"}, "text": "hi"}})
        self.assertEqual(self.tg.texts(), ["Not authorized."])


class Agents(Base):
    def test_menu_choice_is_used(self):
        self.press("ag:reviewer")
        self.ai.script = [reply("done")]
        self.msg("write a note")
        self.drain()
        self.assertEqual(self.memory.task(1)["agent"], "reviewer")
        self.assertIn("Review agent", self.ai.requests[0]["messages"][-1]["content"])

    def test_team_runs_every_stage(self):
        self.ai.script = [reply(f"stage {i}") for i in range(len(agents.TEAM))]
        self.msg("/team build it")
        self.drain()
        task = self.memory.task(1)
        self.assertEqual((task["status"], task["summary"], len(self.ai.requests)), ("done", f"stage {len(agents.TEAM) - 1}", len(agents.TEAM)))
        self.assertIn("stage 2", self.ai.requests[3]["messages"][-1]["content"])

    def test_single_coder_is_default_even_if_team_was_saved(self):
        self.memory.set("agent", "team")
        self.msg("make a calculator")
        self.assertEqual(self.memory.task(1)["agent"], "coder")

    def test_zip_upload_then_undo_and_export(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("a.py", "print(1)")
            z.writestr(".env", "SECRET=1")
        self.tg.blob = data.getvalue()
        self.msg(document={"file_id": "f", "file_name": "p.zip"})
        self.assertTrue((self.ws.root / "src/p/a.py").is_file())
        self.assertFalse((self.ws.root / "src/p/.env").exists())
        self.ws.write("src/p/a.py", "print(2)")
        self.msg("/undo")
        self.assertEqual((self.ws.root / "src/p/a.py").read_text(), "print(1)")
        self.msg("/zip src/p")
        self.assertTrue((self.ws.root / "out/project.zip").is_file())

    def test_memory_and_question_button(self):
        self.msg("/remember use python")
        self.ai.script = [reply(None, ("ask_owner", {"question": "Which?", "options": "A|B"})), reply("done")]
        self.msg("make a tool")
        self.drain()
        self.press("an:1:1")
        self.drain()
        sent = self.ai.requests[-1]["messages"][-1]["content"]
        self.assertIn("use python", sent)
        self.assertIn("Owner answered: B", sent)
        self.assertEqual(self.memory.task(1)["status"], "done")

    def test_follow_up_button(self):
        self.ai.script = [reply("first"), reply("fixed")]
        self.msg("make x")
        self.drain()
        self.press("do:fix:1")
        self.drain()
        self.assertEqual(self.memory.task(2)["agent"], "debugger")

    def test_html_formatting(self):
        out = to_html("## Title\n**b** `a<b`\n| x | y |\n|---|---|\n| 1 | 2 |\n```\nif a < b:\n```")
        for want in ("<b>Title</b>", "<b>b</b>", "<code>a&lt;b</code>", "▪️ 1", "<pre>if a &lt; b:</pre>"):
            self.assertIn(want, out)
        for part in split_markdown("```\n" + "line\n" * 2000 + "```"):
            self.assertEqual(part.count("```"), 2)


class Commands(Base):
    def test_start_files_reset(self):
        self.msg("/start")
        self.msg("/files")
        self.memory.add_exchange(OWNER, "q", "a")
        self.msg("/reset")
        self.assertIn("Karigor AI", self.said())
        self.assertEqual(self.memory.history(OWNER), [])
        self.ws.write("src/a.py", "x=1\n")
        self.msg("/files")
        self.assertIn("src/a.py", self.tg.texts()[-1])

    def test_run_auto(self):
        self.ws.write("notes/a.txt", "hello-file")
        self.msg("/run cat notes/a.txt")
        self.drain()
        self.assertIn("hello-file", self.said())

    def test_run_blocked(self):
        for command in ("sudo ls", "bash -c ls", "cat /etc/passwd", "cat ../data/agent.db", "ls; rm x",
                        "cat .env", "/bin/ls", "env", "curl https://x.y", "rm -rf .", "rm -r src",
                        "ls | wc", "cat 'a", "timeout 5 sudo ls", "grep -f/etc/passwd x", "ls\nsudo ls",
                        "pip install --target=/tmp/x y"):
            with self.subTest(command=command):
                self.assertEqual(classify(command, self.ws)[0], NEVER)

    def test_tiers(self):
        for command in ("ls -la", "pwd", "head -n 5 notes/a", "grep -rn def src"):
            self.assertEqual(classify(command, self.ws)[0], AUTO, command)
        for command in ("python3 src/a.py", "grep -R x src", "rm src/a.py", "git status",
                        "tail -f notes/a", "python3 -c 'print(1); print(2)'"):
            self.assertEqual(classify(command, self.ws)[0], APPROVE, command)

    def test_long_argument(self):
        command = "python3 -c 'x=\"" + "a" * 600 + "\";print(len(x))'"
        self.assertEqual(classify(command, self.ws)[0], APPROVE)
        self.msg("/run " + command)
        self.press(self.tg.buttons()[0])
        self.drain()
        self.assertIn("600", self.tg.texts()[-1])

    def test_symlink_escape(self):
        (self.ws.root / "src" / "link").symlink_to("/etc")
        with self.assertRaises(Denied):
            self.ws.resolve("src/link/passwd")
        with self.assertRaises(Denied):
            self.ws.write("../escape.txt", "x")
        self.assertEqual(classify("cat src/link/passwd", self.ws)[0], NEVER)


class Approvals(Base):
    def test_approve_once(self):
        self.ws.write("src/a.py", "print('ran-ok')\n")
        self.msg("/run python3 src/a.py")
        approve, _ = self.tg.buttons()
        self.press(approve)
        self.drain()
        self.assertIn("ran-ok", self.said())
        self.press(approve)
        self.assertEqual(self.tg.texts()[-1], "Approval already used.")
        self.assertIn("editMessageReplyMarkup", [c[0] for c in self.tg.calls])

    def test_reject(self):
        self.msg("/run touch src/new")
        approve, reject = self.tg.buttons()
        self.press(reject)
        self.press(approve)
        self.drain()
        self.assertFalse((self.ws.root / "src/new").exists())
        self.assertEqual(self.tg.texts()[-1], "Approval already rejected.")

    def test_expired_and_tampered(self):
        self.msg("/run touch src/new")
        self.memory.run("UPDATE approvals SET expires=0")
        self.press(self.tg.buttons()[0])
        self.assertEqual(self.tg.texts()[-1], "Approval expired.")
        self.msg("/run touch src/new")
        self.memory.run("UPDATE approvals SET payload=replace(payload,'src/new','src/evil')")
        self.press(self.tg.buttons()[0])
        self.assertEqual(self.tg.texts()[-1], "Approval payload was altered.")

    def test_code_changed_after_request(self):
        self.ws.write("src/a.py", "print(1)\n")
        self.msg("/run python3 src/a.py")
        self.ws.write("src/a.py", "open('pwned','w')\n")
        self.press(self.tg.buttons()[0])
        self.drain()
        self.assertIn("Files changed after approval", self.said())
        self.assertFalse((self.ws.root / "pwned").exists())

    def test_persists_across_restart(self):
        self.msg("/run touch src/new")
        approve = self.tg.buttons()[0]
        self.memory.db.close()
        self.memory = Memory(self.root / "data" / "agent.db")
        self.ws.memory = self.memory
        self.bot = self.make_bot()
        self.press(approve)
        self.drain()
        self.assertTrue((self.ws.root / "src/new").exists())


class Process(Base):
    def test_env_scrubbed_and_output_redacted(self):
        import os
        os.environ["GROQ_API_KEY"] = "gsk_secret"
        self.addCleanup(os.environ.pop, "GROQ_API_KEY")
        code, out = self.bot.executor.run(
            ["python3", "-c", "import os;print(os.environ.get('GROQ_API_KEY'));print('gsk_'+'secret')"], 10)
        self.assertEqual((code, out.split()), (0, ["None", "[redacted]"]))
        self.assertEqual(list((self.ws.root / "tmp").iterdir()), [])

    def test_timeout_and_big_output(self):
        code, out = self.bot.executor.run(["python3", "-c", "import time;time.sleep(9)"], 1)
        self.assertEqual(code, 124)
        code, out = self.bot.executor.run(["python3", "-c", "print('x'*100000)"], 10)
        self.assertLess(len(out), 4200)

    def test_stop_kills_running_command(self):
        self.msg("/run python3 -c 'import time;time.sleep(30)'")
        self.press(self.tg.buttons()[0])
        worker = threading.Thread(target=self.bot.work_once)
        started = time.time()
        worker.start()
        while self.bot.executor.proc is None and time.time() - started < 5:
            time.sleep(0.02)
        self.msg("/stop")
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertLess(time.time() - started, 8)


class Jobs(Base):
    def test_fast_chat_stores_clean_history(self):
        self.ai.script = [reply("Hello!")]
        self.msg("hi")
        self.drain()
        self.assertEqual(self.tg.texts()[1:], ["Hello!"])
        self.assertEqual([m["role"] for m in self.memory.history(OWNER)], ["user", "assistant"])

    def test_tool_loop_approval_and_verified_report(self):
        self.ai.script = [
            reply(None, ("write_file", {"path": "src/a.py", "content": "print(5)\n"})),
            reply(None, ("run_command", {"command": "python3 src/a.py"})),
            reply(None, ("finish", {"summary": "done it"}))]
        self.msg("/deep make a script")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "waiting_approval")
        self.press(self.tg.buttons()[0])
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "done")
        report = self.tg.texts()[-1]
        self.assertIn(sha256(self.ws.root / "src/a.py"), report)
        self.assertIn("exit 0: python3 src/a.py", report)
        self.assertIn("Tests: not run", report)
        self.assertNotIn("tool", [m["role"] for m in self.ai.requests[-1]["messages"]])
        self.assertIn("exit=0", self.ai.requests[-1]["messages"][-1]["content"])
        self.assertIn("[done]", (self.ws.root / "notes/handoff-1.md").read_text())

    def test_reject_resumes_job_with_do_not_redo(self):
        self.ai.script = [reply(None, ("run_command", {"command": "rm src/a"})), reply("ok, skipped")]
        self.msg("/deep clean")
        self.drain()
        self.press(self.tg.buttons()[1])
        self.drain()
        self.assertIn("owner rejected: rm src/a", self.ai.requests[-1]["messages"][-1]["content"])
        self.assertEqual(self.memory.task(1)["status"], "done")

    def test_bad_syntax_is_reported(self):
        self.ai.script = [reply(None, ("write_file", {"path": "src/b.py", "content": "def ("})),
                          reply("all good"), reply("all good"), reply("all good")]
        self.msg("/deep x")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "failed")
        self.assertIn("WITH PROBLEMS", self.tg.texts()[-1])

    def test_failed_command_is_not_verified_and_append_works(self):
        self.ai.script = [
            reply(None, ("write_file", {"path": "src/c.py", "content": "import sys\n"}),
                  ("write_file", {"path": "src/c.py", "content": "sys.exit(3)\n", "append": True})),
            reply(None, ("run_command", {"command": "python3 src/c.py"})), reply("works"), reply("works"), reply("works")]
        self.msg("/deep x")
        self.drain()
        self.press(self.tg.buttons()[0])
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "failed")
        self.assertIn("exit 3", self.tg.texts()[-1])

    def test_bad_tool_calls_become_errors(self):
        bad = Resp({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "write_file", "arguments": "{broken"}}]}}]})
        self.ai.script = [bad, reply(None, ("nope", {})), reply(None, ("write_file", {"path": "/etc/x",
                          "content": "1"})), reply("fin")]
        self.msg("x")
        self.drain()
        errors = [d for d in self.memory.checkpoints(1, "evidence") if "ERROR" in d[1]]
        self.assertEqual(len(errors), 3)

    def test_fast_promotes_then_pauses_and_resumes(self):
        self.bot = self.make_bot(fast_steps=1, job_steps=2)
        step = reply(None, ("list_files", {}))
        self.ai.script = [step, step]
        self.msg("loop")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "paused")
        self.assertIn("বড় কাজ", self.said())
        self.ai.script = [reply("finished")]
        self.msg("/resume 1")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "done")

    def test_stop_during_model_call(self):
        def stop_then_reply():
            self.msg("/stop")
            return reply(None, ("write_file", {"path": "src/late", "content": "x"}))
        self.ai.script = [stop_then_reply]
        self.msg("/deep x")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "stopped")
        self.assertFalse((self.ws.root / "src/late").exists())

    def test_recover(self):
        a = self.bot.agent.submit(OWNER, OWNER, "a", "job")
        b = self.bot.agent.submit(OWNER, OWNER, "b", "job")
        self.memory.update_task(a, status="running")
        self.memory.update_task(b, status="waiting_approval")
        self.memory.recover()
        self.assertEqual([self.memory.task(i)["status"] for i in (a, b)], ["paused", "paused"])
        self.assertIn("Outcome unknown", self.memory.checkpoints(b, "evidence")[0][1])

    def test_fetch_needs_approval(self):
        self.ai.script = [reply(None, ("fetch_url", {"url": "https://example.com/a"})), reply("read it")]
        self.msg("/deep research")
        self.drain()
        self.assertEqual(list((self.ws.root / "sources").iterdir()), [])
        self.press(self.tg.buttons()[0])
        self.drain()
        self.assertIn("Hello page", next((self.ws.root / "sources").iterdir()).read_text())

    def test_private_urls_blocked(self):
        local = lambda h, p: [(2, 1, 6, "", ("127.0.0.1", 443))]
        for url, resolver in (("http://example.com", PUBLIC), ("https://x.test", local),
                              ("https://u:p@example.com", PUBLIC), ("file:///etc/passwd", PUBLIC)):
            with self.assertRaises(Denied):
                check_url(url, resolver)


class Stability(Base):
    def test_stop_cancels_paused_and_new_message_starts_new_task(self):
        self.ai.script = [reply(None, ("ask_owner", {"question": "?", "options": "A|B"}))]
        self.msg("first job")
        self.drain()
        self.msg("/stop")
        self.assertIn("Stopped 1", self.tg.texts()[-1])
        self.msg("second job")
        self.assertEqual([t["status"] for t in self.memory.all("SELECT status FROM tasks ORDER BY id")],
                         ["stopped", "queued"])

    def test_empty_reply_retries_then_pauses(self):
        self.ai.script = [reply(""), reply("")]
        self.msg("x")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "paused")
        self.ai.script = [reply("ok")]
        self.msg("/resume 1")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "done")

    def test_long_rate_limit_is_scheduled_not_slept(self):
        self.ai.script = [Resp({}, 429, {"retry-after": "300"})]
        self.msg("x")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "paused")
        self.assertGreater(float(self.memory.get("retry:1")), time.time() + 290)

    def test_big_request_is_trimmed_and_413_shrinks(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "বাংলা " * 9000}]
        self.ai.script = [Resp({}, 413), reply("ok")]
        Groq(self.ai, "k", "openai/gpt-oss-120b").chat(messages, search=True, effort="low")
        first, second = self.ai.requests
        self.assertLess(estimate_tokens(first["messages"][-1]["content"]) + first["max_completion_tokens"], 8000)
        self.assertLess(len(second["messages"][-1]["content"]), len(first["messages"][-1]["content"]))
        self.assertNotIn("tools", second)

    def test_400_with_search_falls_back(self):
        self.ai.script = [Resp({"error": "bad"}, 400), reply("ok")]
        Groq(self.ai, "k", "openai/gpt-oss-120b").chat([{"role": "user", "content": "q"}], search=True)
        self.assertNotIn("tools", self.ai.requests[1])


class Coding(Base):
    def test_search_then_edit(self):
        self.ws.write("src/a.txt", "alpha\nbeta\n")
        self.ai.script = [reply(None, ("search_code", {"query": "BETA"})),
                          reply(None, ("edit_file", {"path": "src/a.txt", "old": "beta", "new": "gamma"})),
                          reply("done")]
        self.msg("change it")
        self.drain()
        self.assertIn("src/a.txt:2: beta", self.ai.requests[1]["messages"][-1]["content"])
        self.assertEqual((self.ws.root / "src/a.txt").read_text(), "alpha\ngamma\n")

    def test_ambiguous_edit_is_refused(self):
        self.ws.write("src/a.txt", "x x")
        self.ai.script = [reply(None, ("edit_file", {"path": "src/a.txt", "old": "x", "new": "y"})), reply("done")]
        self.msg("change it")
        self.drain()
        self.assertEqual((self.ws.root / "src/a.txt").read_text(), "x x")
        self.assertIn("found 2 times", self.ai.requests[-1]["messages"][-1]["content"])

    def test_unrun_code_is_sent_back_then_verified(self):
        self.memory.set("auto_until", time.time() + 60)
        self.ai.script = [reply(None, ("write_file", {"path": "src/a.py", "content": "print(1)\n"})),
                          reply("done"),
                          reply(None, ("run_command", {"command": "python3 src/a.py"})),
                          reply("really done")]
        self.msg("make a script")
        self.drain()
        self.assertEqual(self.memory.task(1)["summary"], "really done")
        self.assertNotIn("চালিয়ে দেখা হয়নি", self.tg.texts()[-1])

    def test_never_run_code_is_reported_honestly(self):
        self.ai.script = [reply(None, ("write_file", {"path": "src/a.py", "content": "print(1)\n"})),
                          reply("done"), reply("done"), reply("done")]
        self.msg("make a script")
        self.drain()
        self.assertIn("চালিয়ে দেখা হয়নি", self.tg.texts()[-1])

    def test_research_without_search_is_flagged(self):
        self.ai.script = [reply(None, ("research", {"question": "q"})), reply("from memory"), reply("done")]
        self.msg("check")
        self.drain()
        self.assertIn("web search did not run", self.ai.requests[-1]["messages"][-1]["content"])


class Chat(Base):
    def test_typing_is_shown_while_working(self):
        self.ai.script = [reply("ok")]
        self.msg("x")
        self.drain()
        self.assertIn("sendChatAction", [c[0] for c in self.tg.calls])

    def test_long_pause_is_a_new_message_and_status_shows_wait(self):
        body = {"error": {"message": "tokens per day (TPD)"}}
        self.ai.script = [Resp(body, 429, {"retry-after": "840"})]
        self.msg("x")
        self.drain()
        self.assertEqual(self.tg.calls[-1][0], "sendMessage")
        self.assertIn("দৈনিক", self.tg.texts()[-1])
        self.msg("/status")
        self.assertIn("মিনিট পর চলবে", self.tg.texts()[-1])


class Context(Base):
    def test_compiler_is_bounded(self):
        task = self.bot.agent.submit(OWNER, OWNER, "GOAL-X", "job")
        for i in range(100):
            self.memory.add(task, "evidence", f"item-{i} " + "z" * 1000)
        self.memory.add(task, "decision", "use sqlite")
        text = compile_context(self.memory, self.ws, self.memory.task(task), 8000)[-1]["content"]
        self.assertLess(len(text), 8200)
        for needle in ("GOAL-X", "use sqlite", "item-99", "older entries omitted"):
            self.assertIn(needle, text)
        self.assertNotIn("item-0 ", text)


class Network(Base):
    def test_retry_then_success(self):
        waits = []
        self.ai.script = [Resp({}, 429, {"retry-after": "7"}), ConnectionError("x"), reply("ok")]
        message, _ = Groq(self.ai, "k", "m", sleep=waits.append).chat([])
        self.assertEqual(message["content"], "ok")
        self.assertGreaterEqual(waits[0], 7)

    def test_auth_error_not_retried_and_key_hidden(self):
        self.ai.script = [Resp({}, 401)]
        with self.assertRaises(GroqError) as caught:
            Groq(self.ai, "gsk_secret", "m").chat([])
        self.assertNotIn("gsk_secret", str(caught.exception))
        self.assertEqual(len(self.ai.requests), 1)

    def test_failure_pauses_task(self):
        self.ai.script = [Resp({}, 500)] * 5
        self.msg("x")
        self.drain()
        self.assertEqual(self.memory.task(1)["status"], "paused")

    def test_polling_offset(self):
        self.tg.post = lambda url, **kw: Resp({"ok": True, "result": [{"update_id": 9}]})
        self.bot.poll_once()
        self.assertEqual(self.memory.get("offset"), "10")


class Files(Base):
    def test_upload_sanitised_and_snapshotted(self):
        for blob in (b"one", b"two"):
            self.tg.blob = blob
            self.msg(document={"file_id": "f", "file_name": "../../.env", "file_size": 3})
        self.assertEqual((self.ws.root / "sources/env").read_bytes(), b"two")
        self.assertEqual(next((self.ws.root / ".snapshots/sources").iterdir()).read_bytes(), b"one")
        rows = self.memory.all("SELECT version,status FROM artifacts ORDER BY id")
        self.assertEqual([(r["version"], r["status"]) for r in rows], [(1, "superseded"), (2, "ok")])

    def test_upload_too_big(self):
        self.msg(document={"file_id": "f", "file_name": "a", "file_size": 30 * 1024 * 1024})
        self.assertIn("20 MB", self.said())

    def test_chunks(self):
        text = "😀" * 5000 + "a" * 9000
        parts = list(chunks(text))
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p.encode("utf-16-le")) // 2 <= 4000 for p in parts))


try:
    from PIL import features
    CAN_RENDER = bool(features.check("raqm") and pdf_maker.find_font(pdf_maker.BANGLA_FONTS, "BANGLA_FONT"))
except ImportError:
    CAN_RENDER = False


class Pdf(Base):
    @unittest.skipUnless(CAN_RENDER, "needs Pillow with libraqm and a Bangla font")
    def test_smoke_delivers_document(self):
        self.msg("/pdf-smoke")
        self.assertEqual((self.ws.root / "out/pdf-smoke.pdf").read_bytes()[:5], b"%PDF-", self.said())
        self.assertIn(("sendDocument", {"chat_id": "42"}, "pdf-smoke.pdf"), self.tg.calls)

    def test_html_is_escaped(self):
        page = pdf_maker.to_html("# <script>x</script>\n<img src=http://e>")
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img", page)

    @unittest.skipUnless(CAN_RENDER, "needs Pillow with libraqm and a Bangla font")
    def test_pillow_backend_paginates(self):
        out = self.root / "p.pdf"
        pdf_maker.make_pdf("বাংলা লাইন English\n\n" * 90 + "x" * 500, out, backend="pillow")
        self.assertGreater(len(re.findall(rb"/Type\s*/Page\b", out.read_bytes())), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
