"""Workspace sandbox, effect tiers, command execution, artifacts and URL fetching."""
import hashlib
import html
import ipaddress
import os
import re
import shlex
import signal
import socket
import subprocess
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit

AUTO, NOTIFY, APPROVE, NEVER = "auto", "notify", "approve", "never"
DIRS = ("src", "notes", "sources", "out", "tmp")
NEVER_COMMANDS = set(
    "sudo su doas tsu bash sh zsh fish dash ksh busybox dd mkfs mount umount shutdown reboot halt poweroff "
    "kill pkill killall chown chroot env printenv xargs nohup setsid timeout nice stdbuf nc ncat ssh scp sftp "
    "telnet curl wget".split())
# command -> single-letter flags that stay read-only
SAFE_FLAGS = {"ls": "lah1R", "pwd": "", "cat": "n", "head": "n", "tail": "n", "wc": "lwcm", "grep": "rniclwEF"}


class Denied(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class Workspace:
    def __init__(self, root, memory):
        self.root = Path(root).resolve()
        self.memory = memory
        for d in DIRS + (".snapshots",):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def resolve(self, rel):
        if not isinstance(rel, str) or "\x00" in rel:
            raise Denied("Invalid path")
        p = (self.root / rel).resolve()  # follows symlinks before the containment check
        if not p.is_relative_to(self.root):
            raise Denied("Path is outside the workspace")
        parts = p.relative_to(self.root).parts
        if ".snapshots" in parts or ".git" in parts or any(x.startswith(".env") for x in parts):
            raise Denied("Protected path")
        return p

    def rel(self, p):
        return Path(p).relative_to(self.root).as_posix()

    def files(self):
        found = []
        for base, dirs, names in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
            for n in sorted(names):
                p = Path(base) / n
                if not n.startswith(".") and not p.is_symlink():
                    found.append(self.rel(p))
        return found

    def snapshot(self, rel):
        p = self.resolve(rel)
        if not p.is_file():
            return ""
        dest = self.root / ".snapshots" / f"{self.rel(p)}.{sha256(p)[:12]}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
        return self.rel(dest)

    def register(self, rel, task_id, snapshot=""):
        p = self.resolve(rel)
        rel = self.rel(p)
        with self.memory.lock:
            last = self.memory.one("SELECT MAX(version) v FROM artifacts WHERE path=?", (rel,))["v"] or 0
            self.memory.run("UPDATE artifacts SET status='superseded' WHERE path=?", (rel,))
            digest = sha256(p)
            self.memory.run("INSERT INTO artifacts(path,version,sha256,status,task,snapshot) "
                            "VALUES(?,?,?,'ok',?,?)", (rel, last + 1, digest, task_id, snapshot))
        return {"path": rel, "version": last + 1, "sha256": digest}

    def write(self, rel, content, task_id=None):
        p = self.resolve(rel)
        if p == self.root or p.is_dir():
            raise Denied("Target is a directory")
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        snap = self.snapshot(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.root / "tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, p)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return self.register(rel, task_id, snap)

    def read(self, rel, offset=0, limit=3000):
        p = self.resolve(rel)
        if not p.is_file():
            raise Denied("No such file")
        text = p.read_text(encoding="utf-8", errors="replace")
        offset = max(0, int(offset))
        more = f"\n[more: offset={offset + limit} of {len(text)}]" if len(text) > offset + limit else ""
        return text[offset:offset + limit] + more

    def code_hashes(self, argv):
        """Hashes that bind an approval to the code it was shown for."""
        paths = set()
        for arg in argv[1:]:
            try:
                p = self.resolve(arg)
                if p.is_file():  # raises for over-long arguments such as inline code
                    paths.add(self.rel(p))
            except (Denied, OSError):
                continue
        if re.fullmatch(r"(python[\d.]*|pytest)", argv[0]):
            paths.update(f for f in self.files() if f.endswith(".py"))
        return {f: sha256(self.root / f) for f in sorted(paths)}


def parse_command(command):
    if not isinstance(command, str) or not command.strip():
        raise Denied("Empty command")
    if any(c in command for c in "\n\r\x00"):
        raise Denied("Multi-line commands are not allowed; write a script file instead")
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        argv = list(lex)
    except ValueError as e:
        raise Denied(f"Cannot parse command: {e}") from None
    if any(a and set(a) <= set("();<>|&") for a in argv):
        raise Denied("Shell operators (| ; & > <) are not supported")
    return argv


def classify(command, ws):
    """Return (tier, argv, reason). No shell is ever used."""
    try:
        argv = parse_command(command)
    except Denied as e:
        return NEVER, [], str(e)
    name = argv[0]
    if "/" in name:
        return NEVER, argv, "Use a bare program name"
    if name in NEVER_COMMANDS or name.startswith(("mkfs", "termux-")):
        return NEVER, argv, f"'{name}' is in the Never tier"
    for arg in argv[1:]:
        value = arg
        if arg.startswith("-"):
            value = arg.split("=", 1)[1] if "=" in arg else arg[2:]
        if not value or "://" in value:
            continue
        try:
            target = ws.resolve(value)
        except (Denied, OSError) as e:
            return NEVER, argv, f"Argument '{arg[:60]}': {e}"
        if name in ("rm", "mv", "rmdir") and not arg.startswith("-"):
            if target == ws.root or ws.rel(target) in DIRS:
                return NEVER, argv, "Cannot remove or move the workspace layout"
    if name in SAFE_FLAGS:
        flags = [a for a in argv[1:] if a.startswith("-")]
        if all(len(f) > 1 and set(f[1:]) <= set(SAFE_FLAGS[name]) for f in flags):
            return AUTO, argv, "read-only"
    return APPROVE, argv, "can change files, run code or use the network"


class Executor:
    def __init__(self, ws, secrets=()):
        self.ws = ws
        self.secrets = [s for s in secrets if s]
        self.proc = None
        self.lock = threading.Lock()

    def scrub(self, text):
        for s in self.secrets:
            text = text.replace(s, "[redacted]")
        return text

    def child_env(self, scratch):
        keep = ("PATH", "PREFIX", "LD_LIBRARY_PATH", "LD_PRELOAD", "ANDROID_ROOT", "ANDROID_DATA")
        env = {k: os.environ[k] for k in keep if k in os.environ}
        env.update(HOME=scratch, TMPDIR=scratch, LANG="C.UTF-8", PYTHONDONTWRITEBYTECODE="1")
        return env

    def run(self, argv, timeout):
        """Return (exit_code, output). Kills the whole process group on timeout or stop."""
        with tempfile.TemporaryDirectory(dir=self.ws.root / "tmp") as scratch:
            with tempfile.TemporaryFile(dir=scratch) as log:
                try:
                    with self.lock:
                        self.proc = None
                        self.proc = subprocess.Popen(
                            argv, cwd=self.ws.root, env=self.child_env(scratch), stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    code = self.proc.wait(timeout=timeout)
                    note = ""
                except subprocess.TimeoutExpired:
                    code, note = 124, f"\n[timed out after {timeout}s]"
                except OSError as e:
                    return 127, f"Could not start: {e.strerror}"
                finally:
                    self.kill()
                    if self.proc:
                        self.proc.wait()  # reap after a timeout
                    with self.lock:
                        self.proc = None
                size = log.seek(0, 2)
                log.seek(0)
                out = log.read(2000)
                if size > 4000:
                    log.seek(-2000, 2)
                    out += b"\n[...output truncated...]\n" + log.read()
                else:
                    out += log.read()
        return code, self.scrub(out.decode("utf-8", "replace")) + note

    def kill(self):
        """Also reaps background children left in the process group."""
        with self.lock:
            if self.proc:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


def check_url(url, resolver=socket.getaddrinfo):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.port not in (None, 443):
        raise Denied("Only plain https URLs on port 443 are allowed")
    try:
        infos = resolver(parts.hostname, 443)
    except OSError:
        raise Denied("Host does not resolve") from None
    if not all(ipaddress.ip_address(i[4][0]).is_global for i in infos):
        raise Denied("Private or local addresses are blocked")


def fetch_text(client, url, resolver=socket.getaddrinfo, cap=1_000_000):
    check_url(url, resolver)
    body = b""
    with client.stream("GET", url, follow_redirects=False, timeout=30) as r:
        if r.status_code != 200:
            raise Denied(f"HTTP {r.status_code} (redirects are not followed)")
        for chunk in r.iter_bytes():
            body += chunk
            if len(body) >= cap:
                break
    text = body[:cap].decode("utf-8", "replace")
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s*\n\s*", "\n", re.sub(r"[ \t]+", " ", text)).strip()
