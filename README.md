# AI_Assistent

Self-hosted AI assistant with hybrid RAG, permission-gated tool calling, flexible **Ollama** / **Hugging Face** model routing, and a **Wax + Liquid Glass** web UI.

## Features

- **Hybrid Retrieval + Context Compression**: Combines Okapi BM25 and dense embeddings (`sentence-transformers/all-MiniLM-L6-v2` via `fastembed`), fuses rankings with Reciprocal Rank Fusion (RRF), reranks with a cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`), and deduplicates/compresses passages to a token budget.
- **Flexible Model Routing**: Works with **Ollama** (local) and **Hugging Face Inference Router** (`https://router.huggingface.co/v1`), or any OpenAI-compatible `/v1` endpoint. Supports primary + fallback routing, `HARD_TO_FALLBACK` routing, a circuit breaker, and per-message model switching from the UI composer.
- **Permission-Gated Tools**: Read-only tools (`search_documents`, `list_documents`, `calculate`, `current_time`) run automatically; external side-effect tools (`fetch_web_page`, `send_webhook`) require explicit **Allow / Deny** approval and persist pending actions in SQLite.
- **Knowledge Base & Web Crawling**: Upload `.txt`, `.md`, `.pdf`, `.html`, `.csv`, `.json`, `.log` files, paste text, or crawl same-site pages with Scrapy (with `robots.txt` compliance and SSRF protection).
- **Memory & Correction Lessons**: Persists conversations in SQLite (WAL mode) and turns `👎` feedback with corrections into retrieval-matched lessons for future answers.
- **Wax + Liquid Glass UI**: Mobile-responsive layout with a slide-over workspace drawer, a Claude-style model selector inside the composer, and a right-side Content Window to inspect full answers and highlighted source passages.

---

## Quick Start

### 1. Local Python

```bash
pip install -e ".[dev]"
```

Create a `.env` file (or edit the existing one):

```env
# Local Ollama
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:1.7b
LLM_BASE_URL=http://localhost:11434/v1

# Or Hugging Face Router
# LLM_PROVIDER=huggingface
# HF_TOKEN=hf_your_token_here
# LLM_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

If using Ollama:

```bash
ollama serve
ollama pull qwen3:1.7b
```

Start the server:

```bash
python -m assistant
# or: ai-assistent
```

Open **http://127.0.0.1:8000**.

### 2. Docker Compose (All-in-One with Ollama)

```bash
docker compose up --build
```

This starts **Ollama** in Docker, automatically pulls `LLM_MODEL` (defaults to `qwen3:1.7b`), and launches **AI_Assistent** at **http://127.0.0.1:8000** — no host Ollama installation required. Models are persisted in the `ollama_data` Docker volume.

---

## Configuration (`.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `huggingface` | Primary provider preset: `huggingface` (`hf`), `ollama`, or `groq` |
| `LLM_BASE_URL` | Preset URL | OpenAI-compatible `/v1` base URL |
| `LLM_MODEL` | Preset model | Model ID (`meta-llama/Llama-3.1-8B-Instruct`, `qwen3:8b`, or `openai/gpt-oss-20b`) |
| `LLM_API_KEY` / `HF_TOKEN` / `GROQ_API_KEY` | — | Bearer token for hosted providers |
| `FALLBACK_PROVIDER` | — | Optional fallback preset (`ollama` or `huggingface`) |
| `FALLBACK_BASE_URL` | — | Fallback OpenAI-compatible `/v1` base URL |
| `FALLBACK_MODEL` | — | Fallback model ID |
| `FALLBACK_API_KEY` | — | Fallback Bearer token |
| `HARD_TO_FALLBACK` | `true` | Route long/analytical queries to fallback first |
| `LLM_TIMEOUT_S` | `60` | Per-request LLM timeout in seconds |
| `MAX_STEPS` | `5` | Max tool-calling rounds per turn |
| `CONTEXT_BUDGET_TOKENS` | `1600` | Token budget for compressed RAG context |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | FastEmbed embedding model |
| `RERANKER` | `true` | Enable cross-encoder reranking |
| `ASSISTANT_DATA_DIR` | `./data` | Directory for SQLite databases (`assistant.db`, `embeddings.db`) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Web server bind address and port |

---

## Tests & Evals

```bash
# Run offline unit and API tests
pytest -q

# Check retrieval quality against sample docs (no LLM required)
python -m evals.run_eval --retrieval-only

# Run full end-to-end evals against your configured LLM
python -m evals.run_eval
```

---

## Project Structure

```text
assistant/
  agent.py        # RAG + tool-calling orchestration loop
  config.py       # .env settings & provider presets
  context.py      # Overlap removal & token-budget compression
  crawl.py        # Subprocess Scrapy crawler with SSRF middleware
  documents.py    # Extensible parsers, chunking & SQLite DocumentStore
  embeddings.py   # FastEmbed inference + two-tier LRU/SQLite cache
  llm.py          # OpenAI-compatible router, fallback & circuit breaker
  memory.py       # SQLite conversations & correction-based lessons
  protocols.py    # Structural typing Protocols for core dependencies
  retrieval.py    # BM25, dense search, RRF & cross-encoder reranking
  server.py       # FastAPI routes & static web serving
  tools.py        # Tool registry, Allow/Deny persistence & SSRF/AST guards
web/
  index.html      # App shell, composer model pill & right-side content window
  styles.css      # Wax + Liquid Glass theme & responsive drawer/canvas
  app.js          # Chat, model switching, document inspection & feedback UI
evals/            # End-to-end and retrieval-only evaluation harness
tests/            # Offline pytest suite
```
