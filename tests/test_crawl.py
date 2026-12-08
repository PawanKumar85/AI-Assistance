"""Web fetching with Scrapy: text extraction, a real crawl of a local site, and the safety checks."""

import functools
import http.server
import threading

import pytest
from fastapi.testclient import TestClient

from assistant.crawl import crawl, page_text
from assistant.server import create_app

from .conftest import answer, tool_call

BODY = "<p>" + "HLS players download the playlist again every few seconds to find new segments. " * 4 + "</p>"
PAGES = {
    "index.html": f"""<html><head><title>Streaming guide</title><script>track()</script></head><body>
        <nav><a href="/page2.html">Next</a> Home | About</nav><main><h1>Guide</h1>{BODY}
        <ul><li>Master playlists list variants</li></ul><a href="/page2.html">Failover</a>
        <a href="https://elsewhere.example/x">Other site</a></main><footer>Copyright</footer></body></html>""",
    "page2.html": f"""<html><head><title>Failover</title></head><body><article><h2>Failover</h2>
        <p>{"When the main input fails the origin switches to the backup. " * 5}</p></article></body></html>""",
}


def test_page_text_keeps_content_and_drops_boilerplate():
    page = page_text(PAGES["index.html"])
    assert page["title"] == "Streaming guide"
    assert page["text"].startswith("# Guide") and "Master playlists list variants" in page["text"]
    assert "track()" not in page["text"] and "Copyright" not in page["text"] and "Home | About" not in page["text"]


@pytest.fixture
def site(tmp_path):
    for name, html in PAGES.items():
        (tmp_path / name).write_text(html)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_a_real_scrapy_crawl_follows_links_on_the_same_site(site):
    pages = crawl(f"{site}/index.html", max_pages=5, depth=1, timeout_s=60)
    titles = sorted(p["title"] for p in pages)
    assert titles == ["Failover", "Streaming guide"]  # followed the link, never left the site
    assert all(p["url"].startswith(site) for p in pages)
    assert crawl(f"{site}/index.html", max_pages=1, depth=0, timeout_s=60)[0]["title"] == "Streaming guide"


def test_crawled_pages_replace_their_earlier_copy(docs):
    page = {"url": "https://docs.example.com/a", "title": "A", "text": "Version one of the page. " * 20}
    docs.add_web_pages([page])
    docs.add_web_pages([{**page, "text": "Version two of the page. " * 20}])
    assert len(docs.list()) == 1 and "Version two" in docs.search("version of the page")[0]["text"]
    docs.add_web_pages([{**page, "text": ""}])  # empty replacement must not delete the existing copy
    assert len(docs.list()) == 1 and "Version two" in docs.search("version of the page")[0]["text"]


def test_private_addresses_are_refused(make_assistant):
    bot, _ = make_assistant([])
    c = TestClient(create_app(bot))
    r = c.post("/api/documents/web", json={"url": "http://127.0.0.1:8080/admin"})
    assert r.status_code == 422 and "private" in r.json()["detail"]


def test_the_model_can_only_ask_to_fetch(make_assistant, monkeypatch):
    import assistant.crawl as crawl_mod
    fetched = []
    monkeypatch.setattr(crawl_mod, "crawl_report", lambda url, **kw: fetched.append(url) or (
        [{"url": url, "title": "Docs", "text": "The release ships on Friday. " * 20}], []))
    monkeypatch.setattr("assistant.tools.unsafe_url", lambda url: None)
    bot, _ = make_assistant([tool_call("fetch_web_page", {"url": "https://docs.example.com/release"}),
                             answer("I need your permission to fetch it.")])
    out = bot.ask("What does https://docs.example.com/release say?")
    assert fetched == [] and out["actions"][0]["tool"] == "fetch_web_page"  # nothing fetched without Allow
    result = bot.resolve_action(out["actions"][0]["id"], allow=True)
    assert fetched == ["https://docs.example.com/release"] and "added it to the documents" in result["result"]
    assert bot.docs.list()[0]["source"] == "https://docs.example.com/release"


def test_a_failed_fetch_says_why(site, tmp_path):
    from assistant.crawl import crawl_report, why_not
    (tmp_path / "data.json").write_text('{"a": 1}')
    pages, errors = crawl_report(f"{site}/missing.html", 1, 0, 60)
    assert pages == [] and "HTTP 404" in why_not(errors)
    pages, errors = crawl_report(f"{site}/data.json", 1, 0, 60)
    assert pages == [] and "not an HTML page (application/json)" in why_not(errors)
    assert "refused automated access (HTTP 403)" in why_not([{"error": "HTTP 403", "status": 403}])
    assert "robots.txt" in why_not([{"error": "blocked by the site's robots.txt"}])
