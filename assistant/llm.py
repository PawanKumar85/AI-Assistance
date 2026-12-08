"""Local-first model routing over any OpenAI-compatible chat API (Ollama, llama.cpp server, vLLM, OpenRouter, ...).

The primary provider (a self-hosted model by default) is asked first. The fallback provider (a hosted model) is
asked when the primary can't answer: it is unreachable, times out, returns a server error or a broken reply. A hard
question (long, multi-step, comparative) can go to the fallback first when HARD_TO_FALLBACK is on. Every reply says
which provider answered and, if the first one failed, why.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

HARD = re.compile(r"\b(compare|comparison|analy[sz]e|trade-?offs?|step by step|why .{20,}|explain in detail|plan|design|"
                  r"pros and cons|root cause|summari[sz]e (all|everything))\b", re.I)


def is_hard(question: str) -> bool:
    """A rough signal that a question needs the stronger model: long, or asking for analysis or comparison."""
    return len(question) > 400 or bool(HARD.search(question))


class LLMError(Exception):
    """No provider could answer."""


@dataclass
class Provider:
    name: str  # "local" or "cloud": shown with each answer
    base_url: str
    model: str
    api_key: Optional[str] = None

    def chat(self, client: httpx.Client, messages: List[dict], tools: Optional[List[dict]], timeout: float) -> dict:
        body: Dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            body["tools"], body["tool_choice"] = tools, "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        resp = client.post(f"{self.base_url.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=timeout)
        if resp.status_code >= 400:
            raise LLMError(f"{self.name}: HTTP {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.name}: reply without a message")
        return {"message": message, "usage": data.get("usage") or {}}


class LLMRouter:
    def __init__(self, primary: Provider, fallback: Optional[Provider] = None, hard_to_fallback: bool = True,
                 timeout_s: float = 60, client: Optional[httpx.Client] = None):
        self.primary, self.fallback = primary, fallback
        self.hard_to_fallback = hard_to_fallback
        self.timeout_s = timeout_s
        self._owns_client = client is None
        self.client = client or httpx.Client()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def order(self, hard: bool) -> List[Provider]:
        if not self.fallback:
            return [self.primary]
        if hard and self.hard_to_fallback:
            return [self.fallback, self.primary]
        return [self.primary, self.fallback]

    def chat(self, messages: List[dict], tools: Optional[List[dict]] = None, hard: bool = False) -> dict:
        """{"message", "usage", "provider", "model", "fallback_reason"}: the first provider that answers."""
        reasons = []
        for provider in self.order(hard):
            try:
                out = provider.chat(self.client, messages, tools, self.timeout_s)
            except (httpx.HTTPError, LLMError, ValueError) as e:
                reasons.append(f"{provider.name}: {type(e).__name__}: {str(e)[:160]}")
                continue
            return {**out, "provider": provider.name, "model": provider.model,
                    "fallback_reason": "; ".join(reasons) or None}
        raise LLMError("No model could answer: " + "; ".join(reasons))

    def status(self) -> List[dict]:
        """Whether each provider answers its model list right now (for the page's status badge)."""
        out = []
        for p in [self.primary] + ([self.fallback] if self.fallback else []):
            try:
                headers = {"Authorization": f"Bearer {p.api_key}"} if p.api_key else {}
                r = self.client.get(f"{p.base_url.rstrip('/')}/models", headers=headers, timeout=5)
                ok = r.status_code < 400
            except httpx.HTTPError:
                ok = False
            out.append({"provider": p.name, "model": p.model, "up": ok})
        return out


def from_settings(settings) -> LLMRouter:
    primary = Provider("local", settings.llm_base_url, settings.llm_model, settings.llm_api_key)
    fallback = (Provider("cloud", settings.fallback_base_url, settings.fallback_model, settings.fallback_api_key)
                if settings.fallback_base_url and settings.fallback_model else None)
    return LLMRouter(primary, fallback, settings.hard_to_fallback, settings.llm_timeout_s)
