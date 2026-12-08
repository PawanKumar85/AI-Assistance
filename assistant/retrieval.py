"""Hybrid retrieval: BM25 + dense search, fused with Reciprocal Rank Fusion, then a cross-encoder reranker.

  bm25   Okapi BM25 over the passage text: exact terms win (error codes, names, numbers)
  dense  cosine between the question and each passage embedding: meaning wins ("the video keeps freezing")
The two rankings are merged with RRF (score = sum of 1 / (RRF_K + rank)), which needs no score calibration between
lists. The best RERANK_POOL then go through a cross-encoder (ms-marco-MiniLM-L-6-v2, ONNX via fastembed) that reads
the question and passage together; clearly unrelated ones are dropped. Without the reranker it keeps the RRF order.
"""

import hashlib
import math
import re
import threading
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

RRF_K = 60
BM25_K1, BM25_B = 1.5, 0.75
LIST_DEPTH = 20  # each ranking contributes its top this many to the fusion
RERANK_POOL = 12
RERANK_MIN, RERANK_GAP = -9.0, 5.5  # drop clearly unrelated candidates, and ones far behind the best
RERANK_TRUST = -7.0  # best candidate below this: the reranker isn't sure of anything, keep the fused order
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DENSE_MIN = 0.25  # cosine below which a passage is unrelated (MiniLM)
DOC_CHARS = 700  # what the reranker reads of each passage

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "and", "or", "for", "it", "its", "be", "was", "what",
        "which", "how", "why", "do", "does", "can", "i", "my", "this", "that", "with", "as", "at", "by", "from"}


def tokens(text: str) -> List[str]:
    """Lowercase words and numbers, stop words dropped; dotted names also stay whole (api.example.com)."""
    text = (text or "").lower()
    out = [t for t in _TOKEN.findall(text) if t not in STOP]
    out += re.findall(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", text)
    return out


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        n = len(docs)
        df = Counter(t for c in self.tf for t in c)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> List[float]:
        q = tokens(query)
        out = []
        for tf, length in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1)))
            out.append(s)
        return out


def rrf(rankings: Dict[str, List[str]], k: int = RRF_K, depth: int = LIST_DEPTH) -> List[Tuple[str, float, List[str]]]:
    """[(id, fused score, [rankings it came from])], best first."""
    score: Dict[str, float] = {}
    sources: Dict[str, List[str]] = {}
    for name, ranked in rankings.items():
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
            sources.setdefault(doc_id, []).append(name)
    return sorted(((d, s, sources[d]) for d, s in score.items()), key=lambda x: -x[1])


class Reranker:
    """Cross-encoder, loaded on first use; returns None (fused order is kept) when the model can't be loaded."""

    def __init__(self, model: str = RERANKER_MODEL, score_fn: Optional[Callable[[str, List[str]], List[float]]] = None):
        self.model_name = model
        self.score_fn = score_fn
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    def scores(self, query: str, docs: Sequence[str]) -> Optional[List[float]]:
        if not docs:
            return None
        if self.score_fn is not None:
            return list(self.score_fn(query, list(docs)))
        with self._lock:
            if self._model is None and not self._failed:
                try:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                    self._model = TextCrossEncoder(self.model_name)
                except Exception as e:
                    print(f"[rerank] unavailable ({type(e).__name__}: {e}); using the fused order")
                    self._failed = True
        if self._model is None:
            return None
        return [float(s) for s in self._model.rerank(query, [d[:DOC_CHARS] for d in docs])]


class HybridSearch:
    """Ranks passages for a question. embed: texts -> unit vectors (assistant.embeddings.Embedder)."""

    def __init__(self, embed: Callable[[List[str]], np.ndarray], reranker: Optional[Reranker] = None):
        self.embed = embed
        self.reranker = reranker
        self._bm25: Tuple[Optional[str], Optional[BM25]] = (None, None)
        self._dense_cache: Tuple[Optional[str], Optional[np.ndarray]] = (None, None)
        self._lock = threading.Lock()

    def _bm25_for(self, key: str, texts: List[str]) -> BM25:
        with self._lock:
            if self._bm25[0] != key:  # rebuilt only when the passages change
                self._bm25 = (key, BM25(texts))
            return self._bm25[1]

    def _matrix_for(self, key: str, texts: List[str]) -> np.ndarray:
        with self._lock:
            if self._dense_cache[0] == key and self._dense_cache[1] is not None:
                return self._dense_cache[1]
        mat = np.asarray(self.embed(texts), dtype="float32")
        with self._lock:
            self._dense_cache = (key, mat)
        return mat

    def rank(self, question: str, passages: Dict[str, str], limit: int = 6) -> List[dict]:
        """passages: id -> text. Returns up to `limit` [{"id", "score", "sources", "rrf", "rerank"}], best first."""
        ids = [i for i, t in passages.items() if t and t.strip()]
        if not ids:
            return []
        texts = [passages[i] for i in ids]
        corpus_key = hashlib.sha1("\x00".join(texts).encode()).hexdigest()
        bm = self._bm25_for(corpus_key, texts).scores(question)
        bm25_order = [ids[j] for j in np.argsort(bm)[::-1] if bm[j] > 0]
        try:
            q = np.asarray(self.embed([question])[0], dtype="float32")
            with np.errstate(all="ignore"):
                dense = self._matrix_for(corpus_key, texts) @ (q / (np.linalg.norm(q) or 1.0))
            dense_order = [ids[j] for j in np.argsort(dense)[::-1] if dense[j] >= DENSE_MIN]
        except Exception as e:
            print(f"[retrieval] dense search skipped ({type(e).__name__}: {e})")
            dense_order = []
        pool = rrf({"bm25": bm25_order, "dense": dense_order})[:RERANK_POOL]
        rr = self.reranker.scores(question, [passages[d] for d, _, _ in pool]) if self.reranker and pool else None
        if rr is not None and max(rr) < RERANK_TRUST:
            rr = None
        if rr is not None:
            floor = max(RERANK_MIN, max(rr) - RERANK_GAP)
            order = [i for i in sorted(range(len(pool)), key=lambda i: -rr[i]) if rr[i] >= floor]
        else:
            order = list(range(len(pool)))
        out = []
        for i in order[:limit]:
            d, s, src = pool[i]
            out.append({"id": d, "sources": src, "rrf": round(s, 4), "rerank": round(rr[i], 3) if rr else None,
                        "score": round(1 / (1 + math.exp(-rr[i])), 3) if rr else round(s * RRF_K / 2, 3)})
        return out
