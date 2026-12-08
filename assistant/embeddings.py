"""Text embeddings with a SHA-1 fingerprint cache, so the same text is never embedded twice.

Model: all-MiniLM-L6-v2 (384 dims) through fastembed (ONNX Runtime, no PyTorch), loaded on first use.
Every text is fingerprinted (SHA-1 of the model name and the exact text) before embedding: duplicates inside one
batch are embedded once, a fingerprint seen before comes from memory (an LRU), and vectors are also kept in SQLite so
they survive restarts. A different model means different fingerprints, so vectors are never mixed between models.
"""

import hashlib
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

MEMORY_ITEMS = 20000
DISK_ITEMS = 100000
PRUNE_EVERY = 1000


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class _VectorCache:
    """Two-tier LRU (memory + SQLite) for embedding vectors keyed by SHA-1 fingerprint."""

    def __init__(self, cache_path: Optional[Path], stats: Dict[str, int]):
        self.cache_path = str(cache_path) if cache_path else None
        self.stats = stats
        self._lock = threading.Lock()
        self._memory: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._inserts = 0
        if self.cache_path:
            with self._db() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute("CREATE TABLE IF NOT EXISTS vectors (fp TEXT PRIMARY KEY, vec BLOB NOT NULL, used REAL)")

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.cache_path, timeout=10)
        db.execute("PRAGMA busy_timeout=5000")
        return db

    def _remember(self, fp: str, vec: np.ndarray) -> None:
        self._memory[fp] = vec
        self._memory.move_to_end(fp)
        while len(self._memory) > MEMORY_ITEMS:
            self._memory.popitem(last=False)

    def get_many(self, fps: List[str]) -> Dict[str, np.ndarray]:
        found: Dict[str, np.ndarray] = {}
        with self._lock:
            for fp in fps:
                if fp in self._memory:
                    found[fp] = self._memory[fp]
                    self._memory.move_to_end(fp)
                    self.stats["memory_hits"] += 1
        wanted = [fp for fp in fps if fp not in found]
        if wanted and self.cache_path:
            disk_found: Dict[str, np.ndarray] = {}
            with self._db() as db:
                for i in range(0, len(wanted), 500):
                    chunk = wanted[i:i + 500]
                    rows = db.execute(f"SELECT fp, vec FROM vectors WHERE fp IN ({','.join('?' * len(chunk))})", chunk)
                    for fp, blob in rows:
                        disk_found[fp] = np.frombuffer(blob, dtype="float32").copy()
            if disk_found:
                with self._lock:
                    for fp, vec in disk_found.items():
                        found[fp] = vec
                        self._remember(fp, vec)
                        self.stats["disk_hits"] += 1
        return found

    def put_many(self, items: Dict[str, np.ndarray], batch_duplicates: int) -> None:
        with self._lock:
            self.stats["batch_duplicates"] += batch_duplicates
            for fp, vec in items.items():
                self._remember(fp, vec)
            self.stats["embedded"] += len(items)
        if self.cache_path and items:
            with self._lock, self._db() as db:
                db.executemany("INSERT OR IGNORE INTO vectors (fp, vec, used) VALUES (?, ?, ?)",
                               [(fp, vec.astype("float32").tobytes(), time.time()) for fp, vec in items.items()])
                self._inserts += len(items)
                if self._inserts >= PRUNE_EVERY:
                    self._inserts = 0
                    extra = db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] - DISK_ITEMS
                    if extra > 0:  # least recently used go first
                        db.execute("DELETE FROM vectors WHERE fp IN (SELECT fp FROM vectors ORDER BY used LIMIT ?)",
                                   (extra,))


class Embedder:
    """Callable: texts -> L2-normalised float32 matrix. `encode_fn` replaces the model (tests, other backends)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", cache_path: Optional[Path] = None,
                 encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None, batch_size: int = 32):
        self.model_name = model
        self.encode_fn = encode_fn
        self.batch_size = batch_size  # bounded memory: a large ingest is embedded a batch at a time
        self._model = None
        self._model_lock = threading.Lock()
        self.stats = {"memory_hits": 0, "disk_hits": 0, "embedded": 0, "batch_duplicates": 0}
        self._cache = _VectorCache(cache_path, self.stats)

    def fingerprint(self, text: str) -> str:
        return hashlib.sha1(f"{self.model_name}\n{text}".encode("utf-8")).hexdigest()

    def _run_model(self, texts: List[str]) -> np.ndarray:
        if self.encode_fn is not None:
            return _normalise(self.encode_fn(texts))
        with self._model_lock:
            if self._model is None:
                from fastembed import TextEmbedding  # onnxruntime only loads when something is embedded
                self._model = TextEmbedding(self.model_name)
        return _normalise(np.asarray(list(self._model.embed(texts, batch_size=self.batch_size))))

    def __call__(self, texts: List[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 384), dtype="float32")
        fps = [self.fingerprint(t) for t in texts]
        unique_fps = list(dict.fromkeys(fps))
        found = self._cache.get_many(unique_fps)
        missing = [fp for fp in unique_fps if fp not in found]
        if missing:
            first: Dict[str, str] = {}
            for t, fp in zip(texts, fps):
                first.setdefault(fp, t)  # a text repeated in the batch is embedded once
            new_vecs: Dict[str, np.ndarray] = {}
            for i in range(0, len(missing), self.batch_size):
                part = missing[i:i + self.batch_size]
                for fp, vec in zip(part, self._run_model([first[fp] for fp in part])):
                    new_vecs[fp] = vec
            found.update(new_vecs)
            self._cache.put_many(new_vecs, len(texts) - len(set(fps)))
        return np.stack([found[fp] for fp in fps]).astype("float32")
