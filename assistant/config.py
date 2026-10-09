"""Settings from the environment (.env). Every value has a working default for a local setup with Ollama."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _bool(value: Optional[str], default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    data_dir: Path
    # The model asked first: a self-hosted one by default (Ollama's OpenAI-compatible API).
    llm_base_url: str
    llm_model: str
    llm_api_key: Optional[str]
    # The model asked when the first one is down, too slow or broken (and for hard questions, if enabled).
    fallback_base_url: Optional[str]
    fallback_model: Optional[str]
    fallback_api_key: Optional[str]
    hard_to_fallback: bool
    llm_timeout_s: float
    max_steps: int
    context_budget_tokens: int
    embed_model: str
    reranker: bool
    host: str
    port: int

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def embed_cache_path(self) -> Path:
        return self.data_dir / "embeddings.db"


def load_settings() -> Settings:
    load_dotenv()
    env = os.environ.get
    data_dir = Path(env("ASSISTANT_DATA_DIR") or Path.cwd() / "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        llm_base_url=env("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_model=env("LLM_MODEL", "qwen3:8b"),
        llm_api_key=env("LLM_API_KEY") or None,
        fallback_base_url=env("FALLBACK_BASE_URL") or None,
        fallback_model=env("FALLBACK_MODEL") or None,
        fallback_api_key=env("FALLBACK_API_KEY") or None,
        hard_to_fallback=_bool(env("HARD_TO_FALLBACK"), True),
        llm_timeout_s=float(env("LLM_TIMEOUT_S", "60")),
        max_steps=int(env("MAX_STEPS", "5")),
        context_budget_tokens=int(env("CONTEXT_BUDGET_TOKENS", "1600")),
        embed_model=env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker=_bool(env("RERANKER"), True),
        host=env("HOST", "127.0.0.1"),
        port=int(env("PORT", "8000")),
    )
