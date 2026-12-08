import httpx
import pytest

from assistant.embeddings import Embedder
from assistant.llm import LLMError, LLMRouter, Provider, is_hard

from .conftest import bag_of_words


def test_each_text_is_embedded_once(tmp_path):
    calls = []
    enc = lambda texts: (calls.append(list(texts)), bag_of_words(texts))[1]
    e = Embedder("m", tmp_path / "e.db", encode_fn=enc)
    e(["a", "b", "a"])
    assert calls == [["a", "b"]] and e.stats["batch_duplicates"] == 1  # a duplicate in the batch: embedded once
    e(["a", "b"])
    assert len(calls) == 1 and e.stats["memory_hits"] == 2  # seen before: from memory
    fresh = Embedder("m", tmp_path / "e.db", encode_fn=enc)  # a restart
    fresh(["a"])
    assert len(calls) == 1 and fresh.stats["disk_hits"] == 1  # from the SQLite cache
    other = Embedder("another-model", tmp_path / "e.db", encode_fn=enc)
    other(["a"])
    assert len(calls) == 2  # another model never reuses these vectors


def test_embedder_is_thread_safe(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    e = Embedder("m", tmp_path / "e.db", encode_fn=bag_of_words)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: e([f"item {i % 5}", f"extra {i}"]), range(40)))
    assert all(r.shape == (2, 64) for r in results)


def _router(handler, **kw):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMRouter(Provider("local", "http://local/v1", "qwen3:8b"),
                     Provider("cloud", "https://cloud/v1", "big-model", "key"), client=client, **kw)


def _reply(text):
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})


def test_local_first_then_cloud_when_local_is_down():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if request.url.host == "local":
            raise httpx.ConnectError("refused")
        return _reply("from cloud")
    out = _router(handler).chat([{"role": "user", "content": "hi"}])
    assert seen == ["local", "cloud"] and out["provider"] == "cloud" and "ConnectError" in out["fallback_reason"]


def test_local_answers_when_up_and_hard_questions_go_to_cloud_first():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return _reply("ok")
    r = _router(handler)
    assert r.chat([{"role": "user", "content": "hi"}])["provider"] == "local"
    assert r.chat([{"role": "user", "content": "x"}], hard=True)["provider"] == "cloud"
    assert is_hard("compare the two encoders step by step") and not is_hard("what is HLS?")


def test_no_model_answers():
    def handler(request):
        return httpx.Response(500, text="boom")
    with pytest.raises(LLMError):
        _router(handler).chat([{"role": "user", "content": "hi"}])


def test_circuit_breaker_opens_after_repeated_primary_failures():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if request.url.host == "local":
            raise httpx.ConnectError("refused")
        return _reply("from cloud")

    r = _router(handler, failure_threshold=2, cooldown_s=60.0)
    r.chat([{"role": "user", "content": "1"}])
    r.chat([{"role": "user", "content": "2"}])
    seen.clear()
    out = r.chat([{"role": "user", "content": "3"}])
    assert seen == ["cloud"] and out["provider"] == "cloud" and "circuit open" in out["fallback_reason"]


def test_settings_support_huggingface_and_ollama(monkeypatch, tmp_path):
    from assistant.config import load_settings
    from assistant.llm import from_settings

    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    s_hf = load_settings()
    assert s_hf.llm_provider == "huggingface"
    assert s_hf.llm_base_url == "https://router.huggingface.co/v1"
    assert s_hf.llm_api_key == "hf_test_token"

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("FALLBACK_PROVIDER", "huggingface")
    s_ol = load_settings()
    r = from_settings(s_ol)
    assert r.primary.name == "ollama" and r.primary.base_url == "http://localhost:11434/v1"
    assert r.fallback.name == "huggingface" and r.fallback.api_key == "hf_test_token"

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    s_groq = load_settings()
    assert s_groq.llm_provider == "groq"
    assert s_groq.llm_base_url == "https://api.groq.com/openai/v1"
    assert s_groq.llm_model == "openai/gpt-oss-20b"
    assert s_groq.llm_api_key == "gsk_test_key"
