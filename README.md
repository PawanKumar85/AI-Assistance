# AI_Assistent

A self-hosted AI assistant that answers questions from your own documents. It runs a local model first, falls back
to a hosted one only when it has to, cites its sources, and never takes an outside action without your permission.

Extracted and generalised from the chat assistant of [Stream Graph](https://github.com/PawanKumar85/server-agent),
an OTT stream-monitoring system.

## What it does

- **Hybrid retrieval.** BM25 (exact terms) and dense MiniLM embeddings (meaning) rank your passages, Reciprocal Rank
  Fusion merges the two rankings, and a cross-encoder reranker keeps the passages that really answer the question.
- **Token-efficient context.** Overlapping lines are removed by SHA-1 fingerprint, and each passage keeps only its
  relevant lines within a token budget. The model gets the right context, not more of it.
- **Local first, cloud fallback.** It asks the self-hosted model (Ollama) first. It switches to a hosted model when
  the local one is down, times out or returns an error. Hard questions can go to the hosted model first. Each answer
  shows which model wrote it and why it fell back.
- **Tool calling behind Allow/Deny.** Read-only tools (search the documents, calculate, current time) run at once.
  A tool that acts outside the assistant, such as sending a webhook, is only staged. You see exactly what would be
  sent where and click Allow or Deny. A staged action runs once and expires after 10 minutes. Webhooks only go to
  public http(s) addresses.
- **Learns from feedback.** 👍/👎 on every answer. A 👎 with the right answer becomes a lesson, and the lessons for
  similar questions join the prompt, so the same mistake isn't repeated.
- **Web pages with Scrapy.** "Add from the web" crawls a site into the knowledge base:
  - the same site only, with `robots.txt` obeyed and a polite delay;
  - limited by a page count and a link depth;
  - only the readable text kept (no menus, headers, footers or scripts);
  - re-fetching a URL replaces its old copy.

  The model can also ask to fetch a page (`fetch_web_page`), behind Allow/Deny. Only public addresses can be
  fetched, never localhost or private networks.
- **SHA-1 embedding cache.** The same text is never embedded twice: within a batch, across requests (an in-memory
  LRU) and across restarts (SQLite).
- **Saved chats, an eval harness and a clean web UI.** Add documents (.txt .md .pdf .html), see the sources and tool
  steps behind each answer.

## Architecture

```
question
   │
   ├─▶ hybrid retrieval ── BM25 ─┐
   │                     dense ──┴─▶ RRF ─▶ reranker ─▶ top passages
   │                                                       │
   │                         token-efficient compression ◀─┘
   ▼
 prompt (+ lessons from past corrections)
   │
   ▼
 LLM router ── local (Ollama) ──▶ answer / tool calls
          └── cloud fallback (when local fails or the question is hard)
   │
   ▼
 tool calls ── read-only ─▶ run ─▶ result back to the model (up to MAX_STEPS rounds)
            └─ outside action ─▶ staged ─▶ user: Allow ▶ run once  /  Deny ▶ blocked
```

| Module | What it holds |
|---|---|
| `assistant/retrieval.py` | BM25, RRF, cross-encoder reranker, hybrid search |
| `assistant/context.py` | SHA-1 overlap removal and compression to a token budget |
| `assistant/embeddings.py` | MiniLM embeddings (fastembed / ONNX) with the SHA-1 cache |
| `assistant/documents.py` | Ingest, text extraction, overlapping chunks, search |
| `assistant/crawl.py` | Scrapy crawler (run as a child process) and readable-text extraction |
| `assistant/llm.py` | OpenAI-compatible providers and the local-first router |
| `assistant/tools.py` | The tool registry and the Allow/Deny permission check |
| `assistant/memory.py` | Chats, feedback and lessons (SQLite) |
| `assistant/agent.py` | The loop: retrieve, compress, ask, run tools, answer |
| `assistant/server.py` | FastAPI API and the web page |

## Run it

```bash
# 1. a local model
ollama pull qwen3:8b            # any tool-calling model works, e.g. qwen2.5:3b-instruct on a small machine

# 2. the assistant
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env            # set FALLBACK_* for a hosted fallback (optional)
.venv/bin/python -m assistant   # http://127.0.0.1:8000
```

Add documents from the sidebar (or try `samples/`) and ask away. The first run downloads the embedding and reranker
models (about 170 MB).

It binds to 127.0.0.1 by default and has no login, so keep it local or put it behind your own authentication.

## Test and evaluate

```bash
.venv/bin/python -m pytest                          # 21 offline tests, about 3 s (a real Scrapy crawl of a local site included)
.venv/bin/python -m evals.run_eval --retrieval-only # does the right document come first? (no model needed)
.venv/bin/python -m evals.run_eval                  # end to end with your model, graded
```

On an Apple M4 with `qwen2.5:3b-instruct` through Ollama: retrieval 7/7 and end to end 9/9. That includes refusing
to invent an answer the documents don't have, and using the calculator for arithmetic. Most answers take 1–6 s.

## Configuration

All settings come from `.env`; see `.env.example`.

- `LLM_*`: the local model.
- `FALLBACK_*`: the hosted model; leave empty for local only.
- `HARD_TO_FALLBACK`: send hard questions to the hosted model first.
- `MAX_STEPS`: tool-calling rounds.
- `CONTEXT_BUDGET_TOKENS`: the context budget.
- `RERANKER`: switch the reranker on or off.
- `ASSISTANT_DATA_DIR`: where the data is kept.
