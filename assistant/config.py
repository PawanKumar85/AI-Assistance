"""Settings from the environment (.env). Defaults to Hugging Face Router, with first-class support for Ollama."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv

PROVIDER_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "huggingface": ("https://router.huggingface.co/v1", "meta-llama/Llama-3.1-8B-Instruct"),
    "hf": ("https://router.huggingface.co/v1", "meta-llama/Llama-3.1-8B-Instruct"),
    "ollama": ("http://localhost:11434/v1", "qwen3:8b"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
}


def _norm_provider(value: Optional[str], default: str) -> str:
    p = (value or default).strip().lower()
    return "huggingface" if p == "hf" else p


def _bool(value: Optional[str], default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    data_dir: Path
    # Primary model provider ("huggingface" or "ollama", or any OpenAI-compatible base URL).
    llm_provider: str
    llm_base_url: str
    llm_model: str
    llm_api_key: Optional[str]
    # Optional fallback provider when the primary is down, too slow, or for hard questions.
    fallback_provider: Optional[str]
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
    hf_token = env("HF_TOKEN") or env("HUGGINGFACE_API_KEY") or env("HUGGINGFACEHUB_API_TOKEN") or None
    groq_key = env("GROQ_API_KEY") or None

    llm_provider = _norm_provider(env("LLM_PROVIDER"), "huggingface")
    p_url, p_model = PROVIDER_DEFAULTS.get(llm_provider, PROVIDER_DEFAULTS["huggingface"])
    llm_api_key = env("LLM_API_KEY") or (
        hf_token if llm_provider == "huggingface" else (groq_key if llm_provider == "groq" else None)
    )

    fb_raw = env("FALLBACK_PROVIDER")
    fallback_provider = _norm_provider(fb_raw, "") if fb_raw else None
    fb_url_default, fb_model_default = PROVIDER_DEFAULTS.get(fallback_provider or "", (None, None))
    fallback_base_url = env("FALLBACK_BASE_URL") or fb_url_default
    fallback_model = env("FALLBACK_MODEL") or (fb_model_default if fallback_base_url else None)
    fallback_api_key = env("FALLBACK_API_KEY") or (
        hf_token if fallback_provider == "huggingface" else (groq_key if fallback_provider == "groq" else None)
    )

    return Settings(
        data_dir=data_dir,
        llm_provider=llm_provider,
        llm_base_url=env("LLM_BASE_URL") or p_url,
        llm_model=env("LLM_MODEL") or p_model,
        llm_api_key=llm_api_key,
        fallback_provider=fallback_provider or ("cloud" if fallback_base_url else None),
        fallback_base_url=fallback_base_url,
        fallback_model=fallback_model,
        fallback_api_key=fallback_api_key,
        hard_to_fallback=_bool(env("HARD_TO_FALLBACK"), True),
        llm_timeout_s=float(env("LLM_TIMEOUT_S", "60")),
        max_steps=int(env("MAX_STEPS", "5")),
        context_budget_tokens=int(env("CONTEXT_BUDGET_TOKENS", "1600")),
        embed_model=env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker=_bool(env("RERANKER"), True),
        host=env("HOST", "127.0.0.1"),
        port=int(env("PORT", "8000")),
    )
