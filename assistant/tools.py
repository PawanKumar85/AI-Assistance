"""Tools the model can call, and the permission check in front of the ones that act on the outside world.

    model -> tool request -> permission check -> ALLOW: run  /  DENY: blocked

A read-only tool (search the documents, calculate, ...) runs at once. A tool that acts outside the assistant
(`needs_approval`, e.g. sending a webhook) is never run on the model's say-so: it is staged as a pending action that
the user must Allow; Deny drops it. A pending action runs at most once and expires after ACTION_TTL_S.
"""

import ast
import ipaddress
import json
import operator
import socket
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from .protocols import DocumentRepository, WebFetcher

ACTION_TTL_S = 600
RESULT_CHARS = 4000  # what a tool result may add to the conversation


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, "ToolContext"], str]
    needs_approval: bool = False
    preview: Optional[Callable[[dict], List[str]]] = None  # what the Allow/Deny card shows

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class ToolContext:
    docs: Optional[DocumentRepository] = None
    http: Optional[httpx.Client] = None
    fetch_web: Optional[WebFetcher] = None


@dataclass
class PendingAction:
    id: str
    tool: str
    args: dict
    created: float = field(default_factory=time.time)


class Toolbox:
    def __init__(self, tools: List[Tool], ctx: ToolContext, db_path: Optional[Any] = None):
        self.tools = {t.name: t for t in tools}
        self.ctx = ctx
        self.pending: Dict[str, PendingAction] = {}
        self.db_path = str(db_path) if db_path else None
        self._lock = threading.Lock()
        if self.db_path:
            with self._db() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute("CREATE TABLE IF NOT EXISTS pending_actions "
                           "(id TEXT PRIMARY KEY, tool TEXT NOT NULL, args TEXT NOT NULL, created REAL NOT NULL)")

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.execute("PRAGMA busy_timeout=5000")
        return db

    def specs(self) -> List[dict]:
        return [t.spec() for t in self.tools.values()]

    def call(self, name: str, args: dict) -> dict:
        """{"status": "done", "result"} | {"status": "needs_approval", "action": {...}} | {"status": "error", ...}"""
        tool = self.tools.get(name)
        if tool is None:
            return {"status": "error", "result": f"Unknown tool {name!r}."}
        if not isinstance(args, dict):
            args = {}
        if tool.needs_approval:
            return {"status": "needs_approval", "action": self.stage(tool, args)}
        try:
            return {"status": "done", "result": str(tool.run(args, self.ctx))[:RESULT_CHARS]}
        except Exception as e:
            return {"status": "error", "result": f"{name} failed: {type(e).__name__}: {e}"}

    def stage(self, tool: Tool, args: dict) -> dict:
        self._expire()
        action = PendingAction(id=f"act_{uuid.uuid4().hex[:8]}", tool=tool.name, args=dict(args))
        with self._lock:
            if self.db_path:
                with self._db() as db:
                    db.execute("INSERT INTO pending_actions (id, tool, args, created) VALUES (?, ?, ?, ?)",
                               (action.id, action.tool, json.dumps(action.args), action.created))
            else:
                self.pending[action.id] = action
        lines = tool.preview(args) if tool.preview else [f"{k}: {str(v)[:300]}" for k, v in args.items()]
        return {"id": action.id, "tool": tool.name, "title": tool.description.split(".")[0], "preview": lines}

    def _expire(self) -> None:
        cutoff = time.time() - ACTION_TTL_S
        with self._lock:
            if self.db_path:
                with self._db() as db:
                    db.execute("DELETE FROM pending_actions WHERE created < ?", (cutoff,))
            else:
                for k in [k for k, a in self.pending.items() if a.created < cutoff]:
                    del self.pending[k]

    def _pop_pending(self, action_id: str) -> Optional[PendingAction]:
        with self._lock:
            if self.db_path:
                with self._db() as db:
                    row = db.execute("SELECT tool, args, created FROM pending_actions WHERE id = ?",
                                     (action_id,)).fetchone()
                    if row is None:
                        return None
                    db.execute("DELETE FROM pending_actions WHERE id = ?", (action_id,))
                    return PendingAction(id=action_id, tool=row[0], args=json.loads(row[1]), created=row[2])
            return self.pending.pop(action_id, None)

    def allow(self, action_id: str) -> dict:
        """The user allowed it: run it now, once."""
        self._expire()
        action = self._pop_pending(action_id)
        if action is None:
            return {"status": "error", "result": "That action is no longer pending (already handled or expired)."}
        try:
            return {"status": "done", "result": str(self.tools[action.tool].run(action.args, self.ctx))[:RESULT_CHARS]}
        except Exception as e:
            return {"status": "error", "result": f"{action.tool} failed: {type(e).__name__}: {e}"}

    def deny(self, action_id: str) -> dict:
        action = self._pop_pending(action_id)
        return {"status": "denied" if action else "error",
                "result": "Blocked: nothing was sent." if action else "That action is no longer pending."}


# --- built-in tools -------------------------------------------------------------------------------------------------

def _search(args: dict, ctx: ToolContext) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return "Give a search query."
    hits = ctx.docs.search(query, limit=int(args.get("limit") or 5)) if ctx.docs else []
    if not hits:
        return "No passage in the documents matches that."
    return "\n\n".join(f"[{h['title']} #{h['idx'] + 1}] {h['text']}" for h in hits)


def _list_documents(args: dict, ctx: ToolContext) -> str:
    docs = ctx.docs.list() if ctx.docs else []
    if not docs:
        return "No documents have been added yet."
    return "\n".join(f"- {d['title']} ({d['passages']} passages, {d['chars']:,} characters)" for d in docs)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    """Arithmetic only (+ - * / // % ** and parentheses): no names, calls or attributes."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / // % ** ( ) are allowed")
    return ev(ast.parse(expression, mode="eval"))


def _calculate(args: dict, ctx: ToolContext) -> str:
    expr = str(args.get("expression") or "")
    return f"{expr} = {safe_eval(expr)}"


def _now(args: dict, ctx: ToolContext) -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%A %d %B %Y, %H:%M %Z")


def unsafe_url(url: str) -> Optional[str]:
    """Why this URL must not be called, or None: only http(s) to a public address (no localhost, private networks or
    cloud metadata addresses)."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https"):
        return f"scheme '{parts.scheme or '?'}' not allowed (http/https only)"
    if not parts.hostname:
        return "no host"
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror:
        return f"host '{parts.hostname}' does not resolve"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return f"'{parts.hostname}' resolves to a private/internal address ({ip})"
    return None


def _send_webhook(args: dict, ctx: ToolContext) -> str:
    url = str(args.get("url") or "")
    problem = unsafe_url(url)
    if problem:
        return f"Not sent: {problem}."
    if ctx.http is not None:
        resp = ctx.http.post(url, json={"text": str(args.get("message") or "")}, timeout=10, follow_redirects=False)
    else:
        with httpx.Client() as client:
            resp = client.post(url, json={"text": str(args.get("message") or "")}, timeout=10, follow_redirects=False)
    return f"Sent to {url}: HTTP {resp.status_code}."


def _fetch_web_page(args: dict, ctx: ToolContext) -> str:
    from .crawl import crawl_report, why_not  # Scrapy, in a child process
    url = str(args.get("url") or "")
    problem = unsafe_url(url)
    if problem:
        return f"Not fetched: {problem}."
    fetcher = ctx.fetch_web or crawl_report
    pages, errors = fetcher(url, 1, 0)
    if not pages:
        return why_not(errors)
    added = ctx.docs.add_web_pages(pages) if ctx.docs else []
    title = added[0]["title"] if added else pages[0]["title"]
    return f"Fetched {url} and added it to the documents as '{title}'. Ask again to get an answer from it."


def builtin_tools() -> List[Tool]:
    return [
        Tool("search_documents", "Search the user's documents for passages about a topic. Use it for any question "
             "the documents might answer, with a short keyword query.",
             {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
              "required": ["query"]}, _search),
        Tool("list_documents", "List the documents in the knowledge base.", {"type": "object", "properties": {}},
             _list_documents),
        Tool("calculate", "Evaluate an arithmetic expression exactly (use instead of mental arithmetic).",
             {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
             _calculate),
        Tool("current_time", "The current date and time.", {"type": "object", "properties": {}}, _now),
        Tool("fetch_web_page", "Fetch a web page and add it to the documents, when the user asks about a URL or "
             "something only a web page has. The user must allow it.",
             {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}, _fetch_web_page,
             needs_approval=True, preview=lambda a: [f"Fetch: {a.get('url')}", "Adds the page to your documents"]),
        Tool("send_webhook", "Send a message to a webhook URL (Slack, Discord, a service). The user must allow it.",
             {"type": "object", "properties": {"url": {"type": "string"}, "message": {"type": "string"}},
              "required": ["url", "message"]}, _send_webhook, needs_approval=True,
             preview=lambda a: [f"To: {a.get('url')}", f"Message: {str(a.get('message'))[:300]}"]),
    ]


def parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}
