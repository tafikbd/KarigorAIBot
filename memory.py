"""SQLite persistence: chat history, task ledger, checkpoints, approvals, artifacts."""
import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

ACTIVE = ("queued", "running", "waiting_approval")
CANCELLABLE = ACTIVE + ("paused",)


class Memory:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, owner INTEGER, role TEXT, content TEXT);
        CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, owner INTEGER, chat INTEGER, goal TEXT,
            mode TEXT, status TEXT, next_step TEXT DEFAULT '', summary TEXT DEFAULT '',
            steps_used INTEGER DEFAULT 0, step_budget INTEGER, tokens_used INTEGER DEFAULT 0,
            token_budget INTEGER, retries INTEGER DEFAULT 0, updated REAL);
        CREATE TABLE IF NOT EXISTS checkpoints(id INTEGER PRIMARY KEY, task INTEGER, kind TEXT, data TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS approvals(token TEXT PRIMARY KEY, owner INTEGER, chat INTEGER, task INTEGER,
            payload TEXT, digest TEXT, expires REAL, status TEXT);
        CREATE TABLE IF NOT EXISTS artifacts(id INTEGER PRIMARY KEY, path TEXT, version INTEGER, sha256 TEXT,
            status TEXT, task INTEGER, snapshot TEXT);
        CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
        """)
        have = {r[1] for r in self.db.execute("PRAGMA table_info(tasks)")}
        for name, kind in (("agent", "TEXT DEFAULT 'coder'"), ("stage", "INTEGER DEFAULT 0")):
            if name not in have:  # upgrade an existing database in place
                self.db.execute(f"ALTER TABLE tasks ADD COLUMN {name} {kind}")

    def run(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args)

    def all(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def one(self, sql, args=()):
        rows = self.all(sql, args)
        return rows[0] if rows else None

    # history: only complete, clean user/assistant pairs are stored
    def add_exchange(self, owner, user, assistant):
        with self.lock:
            for role, text in (("user", user), ("assistant", assistant)):
                self.run("INSERT INTO history(owner,role,content) VALUES(?,?,?)", (owner, role, text))

    def history(self, owner, limit=6):
        rows = self.all("SELECT role,content FROM history WHERE owner=? ORDER BY id DESC LIMIT ?", (owner, limit))
        return rows[::-1]

    def reset(self, owner):
        self.run("DELETE FROM history WHERE owner=?", (owner,))

    # tasks
    def create_task(self, owner, chat, goal, mode, steps, tokens):
        cur = self.run("INSERT INTO tasks(owner,chat,goal,mode,status,step_budget,token_budget,updated) "
                       "VALUES(?,?,?,?,'queued',?,?,?)", (owner, chat, goal, mode, steps, tokens, time.time()))
        return cur.lastrowid

    def task(self, task_id):
        return self.one("SELECT * FROM tasks WHERE id=?", (task_id,))

    def update_task(self, task_id, force=False, **fields):
        """A stopped task stays stopped unless force=True (used by /resume)."""
        fields["updated"] = time.time()
        cols = ",".join(f"{k}=?" for k in fields)
        guard = "" if force else " AND status!='stopped'"
        return self.run(f"UPDATE tasks SET {cols} WHERE id=?{guard}", (*fields.values(), task_id)).rowcount == 1

    def claim_task(self):
        with self.lock:
            row = self.one("SELECT * FROM tasks WHERE status='queued' "
                           "ORDER BY CASE mode WHEN 'fast' THEN 0 ELSE 1 END, updated LIMIT 1")
            if row:
                self.update_task(row["id"], status="running")
                row["status"] = "running"
            return row

    def add(self, task_id, kind, data):
        self.run("INSERT INTO checkpoints(task,kind,data,ts) VALUES(?,?,?,?)",
                 (task_id, kind, json.dumps(data, ensure_ascii=False), time.time()))

    def checkpoints(self, task_id, kind=None):
        rows = self.all("SELECT kind,data FROM checkpoints WHERE task=? ORDER BY id", (task_id,))
        return [(r["kind"], json.loads(r["data"])) for r in rows if kind is None or r["kind"] == kind]

    # approvals
    @staticmethod
    def digest(owner, payload_json):
        return hashlib.sha256(f"{owner}\n{payload_json}".encode()).hexdigest()

    def create_approval(self, owner, chat, task_id, payload, ttl):
        token = secrets.token_urlsafe(16)
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        self.run("INSERT INTO approvals VALUES(?,?,?,?,?,?,?,'pending')",
                 (token, owner, chat, task_id, body, self.digest(owner, body), time.time() + ttl))
        return token

    def consume_approval(self, token, owner, approve):
        """Atomic one-time use. Returns (row, None) or (None, reason)."""
        with self.lock:
            row = self.one("SELECT * FROM approvals WHERE token=? AND owner=?", (token, owner))
            if not row:
                return None, "Unknown approval."
            if row["status"] != "pending":
                return None, f"Approval already {row['status']}."
            if row["expires"] <= time.time():
                return None, "Approval expired."
            if self.digest(owner, row["payload"]) != row["digest"]:
                return None, "Approval payload was altered."
            status = "used" if approve else "rejected"
            self.run("UPDATE approvals SET status=? WHERE token=? AND status='pending'", (status, token))
            row["payload"] = json.loads(row["payload"])
            return row, None

    def expire_approvals(self):
        with self.lock:
            rows = self.all("SELECT * FROM approvals WHERE status='pending' AND expires<=?", (time.time(),))
            for r in rows:
                self.run("UPDATE approvals SET status='expired' WHERE token=?", (r["token"],))
            return rows

    def recover(self):
        """After a restart, pause unfinished work so it never mixes with new requests. Returns the ids."""
        with self.lock:
            rows = self.all("SELECT id,status FROM tasks WHERE status='running' OR status='queued' OR "
                            "(status='waiting_approval' AND id NOT IN "
                            "(SELECT task FROM approvals WHERE status='pending' AND task IS NOT NULL))")
            for t in rows:
                if t["status"] == "waiting_approval":
                    self.add(t["id"], "evidence", "Restarted during an approved action. Outcome unknown: "
                                                  "verify state before repeating it.")
                self.update_task(t["id"], status="paused")
            self.run("DELETE FROM kv WHERE key LIKE 'retry:%'")
            self.set("waiting", "")
            return [t["id"] for t in rows]

    # key/value
    def get(self, key, default=None):
        row = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else default

    def set(self, key, value):
        self.run("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, str(value)))
