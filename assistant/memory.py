"""Saved conversations and learning from feedback.

Conversations and messages are kept in SQLite (they survive a refresh and are the same on every device), and each
answer keeps what produced it (steps, sources, model, provider). A 👍 marks an answer as a good example; a 👎 with a
correction becomes a lesson. The lessons closest to a new question (BM25 over the past questions) go into the system
prompt, so a mistake the user corrected isn't repeated.
"""

import json
import sqlite3
import threading
import time
import uuid
from typing import List, Optional

from .retrieval import BM25, tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conv_id TEXT NOT NULL, ts REAL NOT NULL,
                                     role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT);
CREATE INDEX IF NOT EXISTS messages_conv ON messages (conv_id, id);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, message_id INTEGER,
                                     rating INTEGER NOT NULL, question TEXT, answer TEXT, correction TEXT);
"""
MAX_LESSONS = 3


class Memory:
    def __init__(self, path):
        self.path = str(path)
        self.lock = threading.Lock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=5000")
        db.row_factory = sqlite3.Row
        return db

    # --- conversations ---

    def ensure(self, conv_id: Optional[str], first_question: str = "") -> str:
        with self.lock, self._connect() as db:
            if conv_id and db.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone():
                return conv_id
            new_id, now = uuid.uuid4().hex[:12], time.time()
            db.execute("INSERT INTO conversations (id, title, created, updated) VALUES (?,?,?,?)",
                       (new_id, " ".join(first_question.split())[:80] or "New chat", now, now))
            return new_id

    def add(self, conv_id: str, role: str, content: str, meta: Optional[dict] = None) -> int:
        with self.lock, self._connect() as db:
            cur = db.execute("INSERT INTO messages (conv_id, ts, role, content, meta) VALUES (?,?,?,?,?)",
                             (conv_id, time.time(), role, content, json.dumps(meta) if meta else None))
            db.execute("UPDATE conversations SET updated = ? WHERE id = ?", (time.time(), conv_id))
            return cur.lastrowid

    def messages(self, conv_id: str, limit: int = 200) -> List[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM (SELECT * FROM messages WHERE conv_id = ? ORDER BY id DESC LIMIT ?) "
                              "ORDER BY id", (conv_id, limit)).fetchall()
        return [{"id": r["id"], "ts": r["ts"], "role": r["role"], "content": r["content"],
                 "meta": json.loads(r["meta"] or "{}")} for r in rows]

    def history(self, conv_id: Optional[str], turns: int = 6) -> List[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.messages(conv_id, turns * 2)] if conv_id else []

    def conversations(self, limit: int = 50) -> List[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conv_id = c.id) AS n "
                              "FROM conversations c ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def delete(self, conv_id: str) -> bool:
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM messages WHERE conv_id = ?", (conv_id,))
            return db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,)).rowcount > 0

    # --- feedback and lessons ---

    def rate(self, message_id: int, rating: int, correction: Optional[str] = None) -> dict:
        """👍 (1) or 👎 (-1) on an answer; a 👎 with a correction becomes a lesson. Rating again replaces it."""
        if rating not in (1, -1):
            raise ValueError("rating must be 1 or -1")
        with self.lock, self._connect() as db:
            ans = db.execute("SELECT * FROM messages WHERE id = ? AND role = 'assistant'", (message_id,)).fetchone()
            if not ans:
                raise ValueError("no such answer")
            q = db.execute("SELECT content FROM messages WHERE conv_id = ? AND id < ? AND role = 'user' "
                           "ORDER BY id DESC LIMIT 1", (ans["conv_id"], message_id)).fetchone()
            db.execute("DELETE FROM feedback WHERE message_id = ?", (message_id,))
            db.execute("INSERT INTO feedback (ts, message_id, rating, question, answer, correction) VALUES (?,?,?,?,?,?)",
                       (time.time(), message_id, rating, q["content"] if q else None, ans["content"],
                        (correction or "").strip() or None))
        return {"message_id": message_id, "rating": rating, "lesson": bool(rating < 0 and correction)}

    def lessons(self, question: str, limit: int = MAX_LESSONS) -> List[dict]:
        """Corrections the user gave on past answers to questions like this one."""
        with self._connect() as db:
            rows = [dict(r) for r in db.execute("SELECT question, correction FROM feedback WHERE rating < 0 AND "
                                                "correction IS NOT NULL AND question IS NOT NULL ORDER BY id DESC LIMIT 300")]
        q = set(tokens(question))
        if not rows or not q:
            return []
        # Similar = shares at least half of the question's words (BM25's weights mean little over a handful of
        # lessons); among those, BM25 puts the closest first.
        scores = BM25([r["question"] for r in rows]).scores(question)
        similar = [i for i, r in enumerate(rows) if len(q & set(tokens(r["question"]))) / len(q) >= 0.5]
        return [rows[i] for i in sorted(similar, key=lambda i: -scores[i])[:limit]]

    def feedback_stats(self) -> dict:
        with self._connect() as db:
            up, down = db.execute("SELECT SUM(rating > 0), SUM(rating < 0) FROM feedback").fetchone()
        return {"up": up or 0, "down": down or 0}
