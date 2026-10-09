from assistant.context import compress
from assistant.documents import chunk, extract_text
from assistant.retrieval import BM25, HybridSearch, Reranker, rrf

from .conftest import bag_of_words


def test_bm25_prefers_the_exact_term():
    docs = ["the playlist returned HTTP 404", "segments are stale", "a backup feed failed"]
    scores = BM25(docs).scores("why 404")
    assert max(range(3), key=scores.__getitem__) == 0


def test_rrf_rewards_agreement_between_rankings():
    fused = rrf({"bm25": ["a", "b", "c"], "dense": ["b", "a", "d"]})
    assert [d for d, _, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert dict((d, src) for d, _, src in fused)["d"] == ["dense"]


def test_reranker_reorders_and_drops_unrelated():
    passages = {"p1": "on-call answers within 15 minutes", "p2": "leave is 24 days", "p3": "on-call shifts last a week"}
    rr = Reranker(score_fn=lambda q, docs: [5.0 if "week" in d else (1.0 if "on-call" in d else -12.0) for d in docs])
    out = HybridSearch(bag_of_words, rr).rank("how long is an on-call shift", passages, limit=5)
    assert out[0]["id"] == "p3" and "p2" not in [o["id"] for o in out]


def test_chunks_overlap_at_the_boundary():
    text = "\n\n".join(f"Paragraph {i}: " + "word " * 60 for i in range(6))
    parts = chunk(text, size=700)
    assert len(parts) > 1 and all(len(p) <= 700 for p in parts)
    last_para_of_first = parts[0].split("\n\n")[-1]
    assert parts[1].startswith(last_para_of_first)  # a fact split by the boundary is still found whole


def test_extract_text():
    assert "Hello" in extract_text("a.html", b"<html><script>x()</script><p>Hello</p></html>")
    assert "x()" not in extract_text("a.html", b"<script>x()</script><p>Hello</p>")
    try:
        extract_text("a.exe", b"")
        raise AssertionError("should refuse")
    except ValueError:
        pass


def test_context_removes_overlap_and_keeps_the_budget():
    p1 = {"text": "On-call\nShifts last one week.\nAnswer within 15 minutes."}
    p2 = {"text": "On-call\nShifts last one week.\nSwaps need two days notice."}  # the overlap of two chunks
    out, tokens = compress("how long is a shift", [p1, p2])
    assert out[0]["text"].count("Shifts last one week.") == 1
    assert "Shifts last one week." not in out[1]["text"] and "Swaps" in out[1]["text"]
    big = [{"text": "Topic\n" + "\n".join(f"line {i} " + "x" * 80 for i in range(200))}] * 3
    _, t = compress("anything", big, budget_tokens=300)
    assert t["after"] <= 300
