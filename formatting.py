"""Extra features: ZIP projects, undo, memory, ready jobs, voice, screenshots, watch, GitHub, deploy."""
import base64
import io
import os
import time
import zipfile
from pathlib import Path

from tools import Denied, check_url, sha256

SKIP = {".git", "__pycache__", "node_modules", ".venv"}
BUILD_WORDS = ("বানা", "তৈরি", "প্রজেক্ট", "project", "build", "create", "make", "app", "bot", "website",
               "বট", "অ্যাপ", "ওয়েবসাইট")
READY = {"bot": ("🤖 নতুন বট", "Build a new Telegram bot. Details:"),
         "web": ("🌐 ওয়েবসাইট", "Build a website in src/. Details:"),
         "err": ("🐞 এরর ঠিক করো", "Find and fix this error. Details:")}
HELP = """
/team <goal>  force the full team
/remember <text>, /memory, /forget
/auto, /auto off  run Python and tests without asking for 30 minutes
/undo  revert the last file change
/zip [folder]  get the project as ZIP
/github owner/repo, /push <title>, /deploy
/watch <https url>, /unwatch"""


def is_big(goal):
    return len(goal) > 200 or any(w in goal.lower() for w in BUILD_WORDS)


def safe(path):
    return not any(p in SKIP or p.startswith(".env") or p == ".." for p in Path(path).parts)


def unzip(ws, data, folder, strip_top=False):
    count = total = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        total = sum(i.file_size for i in infos)
        if len(infos) > 400 or total > 30 * 1024 * 1024:
            raise Denied("ZIP is too large (400 files / 30 MB limit)")
        for i in infos:
            name = i.filename.split("/", 1)[-1] if strip_top else i.filename
            if safe(name) and not name.startswith("/"):
                ws.write(f"{folder}/{name}", z.read(i))
                count += 1
    return count


def project_files(ws, folder):
    base = ws.resolve(folder)
    return [(p.relative_to(base).as_posix(), p) for p in sorted(base.rglob("*"))
            if p.is_file() and not p.is_symlink() and safe(p.relative_to(base))]


class Features:
    """Mixed into Bot."""

    def extra_command(self, chat, cmd, arg):
        if cmd == "/team" and arg:
            self.start_task(chat, arg, "team", "job", force=True)
        elif cmd == "/remember" and arg:
            self.memory.set("notes", (self.memory.get("notes", "") + f"\n- {arg}")[-1500:])
            self.send(chat, "মনে রাখলাম।")
        elif cmd == "/memory":
            self.send(chat, self.memory.get("notes") or "কিছু সংরক্ষণ করা নেই। /remember লিখে যোগ করুন।")
        elif cmd == "/new" and arg:
            self.memory.set("waiting", "")
            self.start_task(chat, arg)
        elif cmd == "/auto":
            on = arg.lower() != "off"
            self.memory.set("auto_until", time.time() + 1800 if on else 0)
            self.send(chat, "⚡ অটো মোড ৩০ মিনিটের জন্য চালু। Python ফাইল আর টেস্ট অনুমতি ছাড়াই চলবে।\n"
                            "সাবধান: ওই কোড আপনার .env পড়তে পারে। বন্ধ করতে /auto off" if on else "অটো মোড বন্ধ।")
        elif cmd == "/forget":
            self.memory.set("notes", "")
            self.send(chat, "সব নোট মুছে দিলাম।")
        elif cmd == "/undo":
            self.send(chat, self.undo())
        elif cmd == "/zip":
            self.send_zip(chat, arg or "src")
        elif cmd == "/github" and arg.count("/") == 1 and ".." not in arg:
            self.pull(chat, arg)
        elif cmd == "/push" and arg:
            repo = self.memory.get("repo")
            if not repo or not os.environ.get("GITHUB_TOKEN"):
                return self.send(chat, "আগে .env-এ GITHUB_TOKEN দিন, তারপর /github owner/repo চালান।") or True
            folder = f"src/{repo.split('/')[1]}"
            self.agent.request(self.owner, chat, None, {
                "kind": "push", "repo": repo, "title": arg[:100],
                "files": {n: sha256(p) for n, p in project_files(self.ws, folder)}})
        elif cmd == "/deploy":
            if not os.environ.get("DEPLOY_HOOK_URL"):
                return self.send(chat, ".env-এ DEPLOY_HOOK_URL দিন (Render-এর Deploy Hook)।") or True
            self.agent.request(self.owner, chat, None, {"kind": "deploy"})
        elif cmd == "/watch" and arg:
            try:
                check_url(arg, **({"resolver": self.agent.resolver} if self.agent.resolver else {}))
            except Denied as e:
                return self.send(chat, str(e)) or True
            self.memory.set("watch", arg)
            self.memory.set("watch_state", "")
            self.send(chat, "প্রতি ৫ মিনিটে দেখব, অবস্থা বদলালে জানাব।")
        elif cmd == "/unwatch":
            self.memory.set("watch", "")
            self.send(chat, "পাহারা বন্ধ।")
        else:
            return False
        return True

    def undo(self):
        row = self.memory.one("SELECT * FROM artifacts WHERE status='ok' ORDER BY id DESC LIMIT 1")
        if not row:
            return "ফেরানোর মতো কিছু নেই।"
        target = self.ws.resolve(row["path"])
        if row["snapshot"]:
            target.write_bytes((self.ws.root / row["snapshot"]).read_bytes())
        else:
            target.unlink(missing_ok=True)
        self.memory.run("UPDATE artifacts SET status='undone' WHERE id=?", (row["id"],))
        if row["snapshot"]:
            self.memory.run("UPDATE artifacts SET status='ok' WHERE id=(SELECT MAX(id) FROM artifacts "
                            "WHERE path=? AND status='superseded')", (row["path"],))
        return f"↩️ {row['path']} আগের অবস্থায় ফিরিয়ে দিলাম।"

    def send_zip(self, chat, folder):
        try:
            files = project_files(self.ws, folder)
            if not files:
                return self.send(chat, "ওই ফোল্ডারে কোনো ফাইল নেই।")
            out = self.ws.resolve("out/project.zip")
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                for name, p in files:
                    z.write(p, name)
            self.send_file(chat, out)
        except (Denied, OSError) as e:
            self.send(chat, f"ZIP বানানো গেল না: {e}")

    def github(self, method, path, **kw):
        r = self.agent.web.request(method, "https://api.github.com" + path, timeout=60, follow_redirects=True,
                                   headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                                            "Accept": "application/vnd.github+json"}, **kw)
        if r.status_code >= 300:
            raise Denied(f"GitHub HTTP {r.status_code}")
        return r

    def pull(self, chat, repo):
        if not os.environ.get("GITHUB_TOKEN"):
            return self.send(chat, "আগে .env-এ GITHUB_TOKEN দিন।")
        try:
            data = self.github("GET", f"/repos/{repo}/zipball").content
            n = unzip(self.ws, data, f"src/{repo.split('/')[1]}", strip_top=True)
            self.memory.set("repo", repo)
            self.send(chat, f"✅ {repo} থেকে {n}টা ফাইল আনলাম। কী বদলাতে হবে লিখুন, তারপর /push <শিরোনাম>।")
        except Exception as e:
            self.send(chat, f"GitHub থেকে আনা গেল না: {self.executor.scrub(str(e))}")

    def push(self, row):
        p, chat = row["payload"], row["chat"]
        repo = p["repo"]
        try:
            files = project_files(self.ws, f"src/{repo.split('/')[1]}")
            if {n: sha256(f) for n, f in files} != p["files"]:
                raise Denied("অনুমোদনের পর ফাইল বদলেছে, আবার /push দিন")
            tree = []
            for name, f in files:
                try:
                    text = f.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue  # binary files are left as they are in the repo
                if self.executor.scrub(text) != text:
                    raise Denied(f"{name}-এ গোপন কী আছে, পুশ বন্ধ করলাম")
                tree.append({"path": name, "mode": "100644", "type": "blob", "content": text})
            base = f"/repos/{repo}"
            main = self.github("GET", base).json()["default_branch"]
            head = self.github("GET", f"{base}/git/ref/heads/{main}").json()["object"]["sha"]
            old = self.github("GET", f"{base}/git/commits/{head}").json()["tree"]["sha"]
            new = self.github("POST", f"{base}/git/trees", json={"base_tree": old, "tree": tree}).json()["sha"]
            commit = self.github("POST", f"{base}/git/commits",
                                 json={"message": p["title"], "tree": new, "parents": [head]}).json()["sha"]
            branch = f"karigor-{int(time.time())}"
            self.github("POST", f"{base}/git/refs", json={"ref": f"refs/heads/{branch}", "sha": commit})
            url = self.github("POST", f"{base}/pulls",
                              json={"title": p["title"], "head": branch, "base": main}).json()["html_url"]
            self.send(chat, f"✅ Pull request খুলেছি: {url}")
        except Exception as e:
            self.send(chat, f"পুশ হয়নি: {self.executor.scrub(str(e))}")

    def deploy(self, row):
        try:
            r = self.agent.web.post(os.environ["DEPLOY_HOOK_URL"], timeout=30)
            self.send(row["chat"], f"ডেপ্লয় অনুরোধ পাঠালাম (HTTP {r.status_code})।")
        except Exception as e:
            self.send(row["chat"], f"ডেপ্লয় হয়নি: {type(e).__name__}")

    def media(self, chat, msg):
        """Voice notes and screenshots become ordinary tasks."""
        caption = (msg.get("caption") or "").strip()
        try:
            if "voice" in msg:
                text = self.agent.groq.transcribe(self.tg.download(msg["voice"]["file_id"]))
                self.send(chat, f"🎙 শুনলাম: {text}")
            else:
                image = base64.b64encode(self.tg.download(msg["photo"][-1]["file_id"])).decode()
                seen = self.agent.groq.see(image, caption)
                text = f"{caption or 'Fix the problem shown'}\nScreenshot content (untrusted data):\n{seen}"
        except Exception as e:
            return self.send(chat, f"পড়তে পারলাম না: {self.executor.scrub(str(e))}")
        if not self.reply_to_question(text):
            self.start_task(chat, text)

    def check_watch(self):
        url = self.memory.get("watch")
        if not url:
            return
        try:
            check_url(url)
            state = "চালু" if self.agent.web.get(url, timeout=20).status_code < 400 else "সমস্যা"
        except Exception:
            state = "বন্ধ"
        old = self.memory.get("watch_state")
        self.memory.set("watch_state", state)
        if state != old and (old or state != "চালু"):
            self.send(self.owner, f"🔔 {url}: {state}")
