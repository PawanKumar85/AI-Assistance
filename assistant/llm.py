"""Local-first model routing over any OpenAI-compatible chat API (Ollama, llama.cpp server, vLLM, OpenRouter, ...).

The primary provider (a self-hosted model by default) is asked first. The fallback provider (a hosted model) is
asked when the primary can't answer: it is unreachable, times out, returns a server error or a broken reply. A hard
question (long, multi-step, comparative) can go to the fallback first when HARD_TO_FALLBACK is on. Every reply says
which provider answered and, if the first one failed, why.
"""

import re
import threading
import time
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

    def chat(self, client: httpx.Client, messages: List[dict], tools: Optional[List[dict]], timeout: float,
             model: Optional[str] = None) -> dict:
        chosen_model = model or self.model
        body: Dict[str, Any] = {"model": chosen_model, "messages": messages, "temperature": 0.2}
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
        return {"message": message, "usage": data.get("usage") or {}, "model": chosen_model}


class LLMRouter:
    def __init__(self, primary: Provider, fallback: Optional[Provider] = None, hard_to_fallback: bool = True,
                 timeout_s: float = 60, client: Optional[httpx.Client] = None,
                 failure_threshold: int = 3, cooldown_s: float = 30.0):
        self.primary, self.fallback = primary, fallback
        self.hard_to_fallback = hard_to_fallback
        self.timeout_s = timeout_s
        self._owns_client = client is None
        self.client = client or httpx.Client()
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._primary_failures = 0
        self._circuit_open_until = 0.0

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _circuit_open(self) -> bool:
        with self._lock:
            return bool(self.fallback) and time.monotonic() < self._circuit_open_until

    def _record_primary(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._primary_failures = 0
                self._circuit_open_until = 0.0
            else:
                self._primary_failures += 1
                if self.fallback and self._primary_failures >= self.failure_threshold:
                    self._circuit_open_until = time.monotonic() + self.cooldown_s

    def order(self, hard: bool, preferred_provider: Optional[str] = None) -> List[Provider]:
        if not self.fallback:
            return [self.primary]
        if preferred_provider == self.fallback.name:
            return [self.fallback, self.primary]
        if preferred_provider == self.primary.name:
            return [self.primary, self.fallback]
        if (hard and self.hard_to_fallback) or self._circuit_open():
            return [self.fallback, self.primary]
        return [self.primary, self.fallback]

    def chat(self, messages: List[dict], tools: Optional[List[dict]] = None, hard: bool = False,
             model: Optional[str] = None, provider: Optional[str] = None) -> dict:
        """{"message", "usage", "provider", "model", "fallback_reason"}: the first provider that answers."""
        reasons = []
        circuit_open = self._circuit_open()
        if circuit_open and provider != self.primary.name:
            reasons.append(f"{self.primary.name}: circuit open")
        for p in self.order(hard, preferred_provider=provider):
            try:
                override = model if (model and (not provider or p.name == provider)) else None
                out = p.chat(self.client, messages, tools, self.timeout_s, model=override)
            except (httpx.HTTPError, LLMError, ValueError) as e:
                if p is self.primary:
                    self._record_primary(False)
                reasons.append(f"{p.name}: {type(e).__name__}: {str(e)[:160]}")
                continue
            if p is self.primary:
                self._record_primary(True)
            return {**out, "provider": p.name, "model": out.get("model") or p.model,
                    "fallback_reason": "; ".join(reasons) or None}
        raise LLMError("No model could answer: " + "; ".join(reasons))

    def available_models(self) -> List[dict]:
        """List models from each configured provider (with the configured default always included)."""
        out: List[dict] = []
        seen = set()
        for idx, p in enumerate([self.primary] + ([self.fallback] if self.fallback else [])):
            discovered: List[str] = []
            up = False
            try:
                headers = {"Authorization": f"Bearer {p.api_key}"} if p.api_key else {}
                r = self.client.get(f"{p.base_url.rstrip('/')}/models", headers=headers, timeout=5)
                up = r.status_code < 400
                if up:
                    data = r.json().get("data") or []
                    discovered = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
            except (httpx.HTTPError, ValueError):
                up = False
            for m_id in [p.model, *discovered]:
                key = (p.name, m_id)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"provider": p.name, "model": m_id, "up": up, "default": idx == 0 and m_id == p.model})
        return out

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
    primary_name = getattr(settings, "llm_provider", "local")
    primary = Provider(primary_name, settings.llm_base_url, settings.llm_model, settings.llm_api_key)
    fallback_name = getattr(settings, "fallback_provider", None) or "cloud"
    fallback = (Provider(fallback_name, settings.fallback_base_url, settings.fallback_model, settings.fallback_api_key)
                if settings.fallback_base_url and settings.fallback_model else None)
    return LLMRouter(primary, fallback, settings.hard_to_fallback, settings.llm_timeout_s)
