"""The knowledge base: documents you add (text, Markdown, HTML, PDF) split into passages and searched with hybrid
retrieval (retrieval.py). Kept in SQLite; passage embeddings come from the SHA-1 cache, so re-adding or editing a
document only embeds the passages that changed."""

import html
import io
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .retrieval import HybridSearch, Reranker

CHUNK_CHARS = 900  # passage size: long enough for a fact with its context, short enough to rank precisely
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT, added REAL NOT NULL,
                                      chars INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS passages (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, idx INTEGER NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS passages_doc ON passages (doc_id, idx);
"""
# Parser registry populated below after html_to_text is defined.


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<(br|/p|/div|/li|/h[1-6]|/tr)>", "\n", raw)
    return html.unescape(re.sub(r"<[^>]+>", " ", raw))


def _parse_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _parse_html(data: bytes) -> str:
    return html_to_text(data.decode("utf-8", errors="replace"))


def _parse_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("reading PDFs needs the 'pypdf' package")
    try:
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    except Exception as e:
        raise ValueError(f"could not read the PDF: {e}")


PARSERS: Dict[str, Callable[[bytes], str]] = {
    ".txt": _parse_text,
    ".md": _parse_text,
    ".markdown": _parse_text,
    ".csv": _parse_text,
    ".json": _parse_text,
    ".log": _parse_text,
    ".html": _parse_html,
    ".htm": _parse_html,
    ".pdf": _parse_pdf,
}
SUPPORTED = tuple(PARSERS)


def register_parser(ext: str, parser: Callable[[bytes], str]) -> None:
    """Register a text extractor for a file extension (e.g. '.rst')."""
    global SUPPORTED
    PARSERS[ext.lower() if ext.startswith(".") else f".{ext.lower()}"] = parser
    SUPPORTED = tuple(PARSERS)


def extract_text(filename: str, data: bytes) -> str:
    """Plain text from an uploaded file. Raises ValueError for an unsupported type or an unreadable PDF."""
    ext = Path(filename).suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"unsupported file type: {filename} (use {', '.join(PARSERS)})")
    return parser(data)


def chunk(text: str, size: int = CHUNK_CHARS) -> List[str]:
    """Passages of about `size` characters, split at paragraph (then sentence) boundaries; each passage after the
    first starts with the last paragraph of the one before, so a fact split across a boundary is still found whole."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if p.strip()]
    pieces: List[str] = []
    for p in paras:
        if len(p) <= size:
            pieces.append(p)
            continue
        sentences, buf = re.split(r"(?<=[.!?])\s+", p), ""
        for s in sentences:
            while len(s) > size:  # one enormous "sentence" (a table, a log line run): hard split
                pieces.append(s[:size]); s = s[size:]
            if len(buf) + len(s) + 1 > size and buf:
                pieces.append(buf); buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            pieces.append(buf)
    out, current, last = [], "", ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            out.append(current)
            current = (last + "\n\n" + piece) if last and len(last) + len(piece) + 2 <= size else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
        last = piece
    if current:
        out.append(current)
    return out


class DocumentStore:
    def __init__(self, path, embed: Callable, reranker: Optional[Reranker] = None):
        self.path = str(path)
        self.lock = threading.Lock()
        self.search_engine = HybridSearch(embed, reranker)
        self.embed = embed
        self._passages_cache: Optional[Dict[str, dict]] = None
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=5000")
        db.row_factory = sqlite3.Row
        return db

    def add_text(self, title: str, text: str, source: Optional[str] = None) -> dict:
        title = " ".join((title or "").split())[:200] or "Untitled"
        passages = chunk(text or "")
        if not passages:
            raise ValueError("the document has no text")
        doc_id = uuid.uuid4().hex[:12]
        self.embed(passages)  # embedded now (cached by fingerprint), so the first question is fast
        with self.lock, self._connect() as db:
            db.execute("INSERT INTO documents (id, title, source, added, chars) VALUES (?,?,?,?,?)",
                       (doc_id, title, source, time.time(), len(text)))
            db.executemany("INSERT INTO passages (id, doc_id, idx, text) VALUES (?,?,?,?)",
                           [(f"{doc_id}:{i}", doc_id, i, p) for i, p in enumerate(passages)])
            self._passages_cache = None
        return {"id": doc_id, "title": title, "passages": len(passages), "chars": len(text)}

    def add_file(self, filename: str, data: bytes) -> dict:
        return self.add_text(re.sub(r"\.[a-z0-9]+$", "", filename, flags=re.I), extract_text(filename, data), filename)

    def add_web_pages(self, pages: List[dict]) -> List[dict]:
        """Crawled pages ({"url", "title", "text"}) as documents; a page fetched before is replaced, not duplicated."""
        added = []
        for page in pages:
            with self.lock, self._connect() as db:
                old = [r["id"] for r in db.execute("SELECT id FROM documents WHERE source = ?", (page["url"],))]
            try:
                doc = self.add_text(page.get("title") or page["url"], page["text"], page["url"])
            except ValueError:
                continue
            for doc_id in old:
                self.delete(doc_id)
            added.append({**doc, "url": page["url"], "replaced": bool(old)})
        return added

    def list(self) -> List[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT d.*, (SELECT COUNT(*) FROM passages p WHERE p.doc_id = d.id) AS passages "
                              "FROM documents d ORDER BY added DESC").fetchall()
        return [dict(r) for r in rows]

    def get(self, doc_id: str) -> Optional[dict]:
        with self._connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not doc:
                return None
            passages = db.execute("SELECT idx, text FROM passages WHERE doc_id = ? ORDER BY idx", (doc_id,)).fetchall()
        return {**dict(doc), "passages": [{"idx": p["idx"], "text": p["text"]} for p in passages]}

    def delete(self, doc_id: str) -> bool:
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM passages WHERE doc_id = ?", (doc_id,))
            deleted = db.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0
            if deleted:
                self._passages_cache = None
            return deleted

    def passages(self) -> Dict[str, dict]:
        with self.lock:
            if self._passages_cache is not None:
                return self._passages_cache
            with self._connect() as db:
                rows = db.execute("SELECT p.id, p.text, p.idx, d.title, d.id AS doc_id FROM passages p "
                                  "JOIN documents d ON d.id = p.doc_id").fetchall()
            self._passages_cache = {r["id"]: dict(r) for r in rows}
            return self._passages_cache

    def search(self, question: str, limit: int = 6) -> List[dict]:
        """The passages that best answer `question`: [{"id", "doc_id", "title", "text", "score", "sources"}]."""
        all_passages = self.passages()
        ranked = self.search_engine.rank(question, {i: p["text"] for i, p in all_passages.items()}, limit)
        return [{**all_passages[r["id"]], **r} for r in ranked]
