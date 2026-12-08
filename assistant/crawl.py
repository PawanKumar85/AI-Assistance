"""Fetch web pages with Scrapy, for the knowledge base and the fetch_web_page tool.

A polite, bounded crawl from a start URL: the same site only, robots.txt obeyed, a delay between requests, at most
`max_pages` pages and `depth` links deep. Each page keeps only its readable text (headings, paragraphs, lists, code,
tables) with the menus, headers, footers and scripts removed.

Scrapy's engine (the Twisted reactor) can start only once per process, so the web server runs every crawl in a
child process (`python -m assistant.crawl ...`, see `crawl()`), which prints one JSON page per line.
"""

import argparse
import json
import re
import subprocess
import sys
from typing import List, Tuple
from urllib.parse import urlparse

from parsel import Selector

DROP = "//script|//style|//noscript|//nav|//header|//footer|//aside|//form|//svg|//iframe"
BLOCKS = " | ".join(f".//{t}" for t in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote",
                                          "td", "th", "dt", "dd"))  # readable blocks, in page order
MIN_PAGE_CHARS = 200  # shorter pages are navigation stubs, not content
CRAWL_TIMEOUT_S = 180


def page_text(html: str) -> dict:
    """{"title", "text"} of a page: its readable blocks, one per paragraph, boilerplate removed."""
    sel = Selector(text=html)
    title = " ".join(sel.xpath("//title/text()").getall()).strip()
    for el in sel.xpath(DROP):
        el.drop()
    root = sel.xpath("//main") or sel.xpath("//article") or sel.xpath("//body") or sel
    blocks, seen = [], set()
    for block in root[0].xpath(BLOCKS):
        text = re.sub(r"\s+", " ", " ".join(block.xpath(".//text()").getall())).strip()
        if len(text) < 3 or text in seen:
            continue  # a nested block (li > p) repeats its text: keep it once
        seen.add(text)
        level = block.root.tag if isinstance(block.root.tag, str) else ""
        blocks.append(f"{'#' * int(level[1])} {text}" if re.fullmatch(r"h[1-6]", level) else text)
    if not blocks:  # no structure: the plain text of the page
        blocks = [re.sub(r"\s+", " ", " ".join(root[0].xpath(".//text()").getall())).strip()]
    return {"title": title or (blocks[0][:80] if blocks else ""), "text": "\n\n".join(b for b in blocks if b)}


def run_spider(url: str, max_pages: int, depth: int) -> None:
    """Runs in the child process: crawls and prints {"url", "title", "text"} per page as JSON lines on stdout."""
    import scrapy
    from scrapy.crawler import CrawlerProcess
    from scrapy.exceptions import IgnoreRequest
    from scrapy.linkextractors import LinkExtractor

    from .tools import unsafe_url

    host = urlparse(url).hostname or ""
    start_is_public = unsafe_url(url) is None

    class SafeUrlMiddleware:
        def process_request(self, request, spider):
            if not start_is_public:
                return
            problem = unsafe_url(request.url)
            if problem:
                raise IgnoreRequest(f"unsafe URL: {problem}")

    def emit(record: dict) -> None:
        print(json.dumps(record), flush=True)

    class PageSpider(scrapy.Spider):
        name = "pages"
        allowed_domains = [host]
        links = LinkExtractor(unique=True)  # same-site filter below: allow_domains doesn't match an IP:port host

        def start_requests(self):
            # The start URL also reports why it failed (refused, robots.txt, not HTML, no text), so the user sees the
            # real reason; followed links that fail are just skipped.
            yield scrapy.Request(url, callback=self.parse, errback=self.failed,
                                 meta={"handle_httpstatus_all": True, "start": True})

        def failed(self, failure):
            if failure.check(IgnoreRequest):
                msg = str(failure.value) if failure.value else ""
                reason = msg if msg.startswith("unsafe URL:") else "blocked by the site's robots.txt"
            else:
                reason = f"{failure.type.__name__}: {failure.getErrorMessage()[:200]}"
            emit({"error": reason, "url": failure.request.url})

        def parse(self, response):
            start = response.meta.get("start")
            if response.status >= 400:
                if start:
                    emit({"error": f"HTTP {response.status}", "status": response.status, "url": response.url})
                return
            kind = response.headers.get("Content-Type", b"").decode("latin-1", "ignore").lower()
            if "html" not in kind:
                if start:
                    emit({"error": f"not an HTML page ({kind.split(';')[0] or 'unknown type'})", "url": response.url})
                return
            page = page_text(response.text)
            if len(page["text"]) >= MIN_PAGE_CHARS:
                emit({"url": response.url, **page})
            elif start:
                emit({"error": "no readable text on the page (it may be built by JavaScript)", "url": response.url})
            for link in self.links.extract_links(response):
                parsed = urlparse(link.url)
                if parsed.scheme in ("http", "https") and parsed.hostname == host:  # this site only
                    yield response.follow(link.url, callback=self.parse)

    process = CrawlerProcess(settings={
        "USER_AGENT": "AI_Assistent/0.1 (+https://github.com/PawanKumar85)",
        "ROBOTSTXT_OBEY": True,
        "DEPTH_LIMIT": depth,
        "CLOSESPIDER_PAGECOUNT": max_pages,
        "CONCURRENT_REQUESTS": 4,
        "DOWNLOAD_DELAY": 0.5,
        "DOWNLOAD_TIMEOUT": 20,
        "DOWNLOAD_MAXSIZE": 5 * 1024 * 1024,
        "LOG_LEVEL": "ERROR",
        "TELNETCONSOLE_ENABLED": False,
        "REQUEST_FINGERPRINTER_IMPLEMENTATION": "2.7",
        "DOWNLOADER_MIDDLEWARES": {SafeUrlMiddleware: 100},
    })
    process.crawl(PageSpider)
    process.start()


def crawl(url: str, max_pages: int = 10, depth: int = 1, timeout_s: float = CRAWL_TIMEOUT_S) -> List[dict]:
    """Crawls in a child process and returns [{"url", "title", "text"}] (at most max_pages)."""
    return crawl_report(url, max_pages, depth, timeout_s)[0]


def why_not(errors: List[dict]) -> str:
    """A plain explanation of why nothing could be fetched, with what to do instead."""
    if not errors:
        return "Nothing readable found on that page."
    e = errors[0]
    if e.get("status") in (401, 403, 429):
        return (f"The site refused automated access (HTTP {e['status']}). Many sites block crawlers; open the page in "
                "your browser, save it (or print it to PDF) and upload the file instead.")
    if e.get("status") == 404:
        return "That page doesn't exist (HTTP 404). Check the address."
    if "robots.txt" in e["error"]:
        return "The site's robots.txt asks crawlers not to fetch that page, so it was skipped. Upload a saved copy instead."
    return f"Couldn't fetch it: {e['error']}."


def crawl_report(url: str, max_pages: int = 10, depth: int = 1,
                 timeout_s: float = CRAWL_TIMEOUT_S) -> Tuple[List[dict], List[dict]]:
    """(pages, errors): the pages fetched, and why the start URL failed if it did."""
    cmd = [sys.executable, "-m", "assistant.crawl", url, "--max-pages", str(max_pages), "--depth", str(depth)]
    timed_out = False
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")  # keep what came in time
    else:
        out = done.stdout
    pages, errors = [], []
    for line in out.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        (errors if "error" in record else pages).append(record)
    if not pages and not errors and timed_out:
        errors.append({"error": "the site took too long to answer"})
    return pages[:max_pages], errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crawl a site and print its pages as JSON lines")
    parser.add_argument("url")
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--depth", type=int, default=1)
    a = parser.parse_args()
    run_spider(a.url, a.max_pages, a.depth)
