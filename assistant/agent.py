"""The assistant: retrieve -> compress -> ask the model -> run its tool calls -> answer, with sources.

1. Hybrid retrieval picks the passages that answer the question (BM25 + dense + RRF + reranker).
2. The context is compressed to a token budget (overlap removed, only relevant lines).
3. The model (local first, cloud fallback) answers from it, citing [1], [2], ... It may call tools for up to MAX_STEPS
   rounds; a tool that acts outside the assistant is staged for the user's Allow/Deny instead of run.
4. Lessons from the user's earlier corrections join the system prompt; the exchange is saved with its steps.
"""

import time
from typing import List, Optional

from . import llm as llm_mod
from .context import compress
from .protocols import DocumentRepository, LLMBackend, MemoryStore
from .tools import Toolbox, parse_arguments

SYSTEM = """Your name is AI_Assistent. You are a precise, friendly self-hosted assistant that answers from the user's
documents.
- Answer from the context below when it covers the question, and cite passages like [1] or [2].
- If neither the context nor a tool gives the answer, say you don't know. Never invent facts, numbers or sources.
- Use tools when they help: search_documents for more passages, calculate for arithmetic, current_time for dates.
- Actions that reach the outside world (like send_webhook) need the user's permission: request them only when asked.
- Be concise and plain. Use short paragraphs or bullet points."""


class Assistant:
    def __init__(self, router: LLMBackend, toolbox: Toolbox, docs: Optional[DocumentRepository],
                 memory: MemoryStore, max_steps: int = 5,
                 context_budget_tokens: int = 1600, retrieve_k: int = 6):
        self.llm, self.tools, self.docs, self.memory = router, toolbox, docs, memory
        self.max_steps = max_steps
        self.budget = context_budget_tokens
        self.retrieve_k = retrieve_k

    def _context(self, question: str):
        hits = self.docs.search(question, limit=self.retrieve_k) if self.docs else []
        passages, tokens = compress(question, hits, self.budget)
        sources = [{"n": i + 1, "title": p["title"], "doc_id": p["doc_id"], "passage": p["idx"] + 1,
                    "score": p.get("score"), "via": p.get("sources")} for i, p in enumerate(passages)]
        text = "\n\n".join(f"[{s['n']}] ({s['title']}, passage {s['passage']})\n{p['text']}"
                           for s, p in zip(sources, passages))
        return text, sources, tokens

    def _system(self, question: str, context: str) -> str:
        parts = [SYSTEM]
        lessons = self.memory.lessons(question) if self.memory else []
        if lessons:
            parts.append("Corrections the user gave on similar questions (follow them):\n" +
                         "\n".join(f"- Q: {l['question']}\n  Correct answer: {l['correction']}" for l in lessons))
        parts.append("Context from the documents:\n" + (context or "(no relevant passages found)"))
        return "\n\n".join(parts)

    def ask(self, question: str, conversation_id: Optional[str] = None,
            model: Optional[str] = None, provider: Optional[str] = None) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("empty question")
        started = time.monotonic()
        conv = self.memory.ensure(conversation_id, question)
        history = self.memory.history(conv)
        context, sources, ctx_tokens = self._context(question)
        messages = [{"role": "system", "content": self._system(question, context)}, *history,
                    {"role": "user", "content": question}]
        hard = llm_mod.is_hard(question)
        steps: List[dict] = []
        actions: List[dict] = []
        answer, last = "", {}
        for _ in range(self.max_steps):
            extra = {}
            if model:
                extra["model"] = model
            if provider:
                extra["provider"] = provider
            last = self.llm.chat(messages, self.tools.specs(), hard=hard, **extra)
            msg = last["message"]
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = (msg.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call.get("function") or {}
                name, args = fn.get("name", ""), parse_arguments(fn.get("arguments"))
                out = self.tools.call(name, args)
                if out["status"] == "needs_approval":
                    actions.append(out["action"])
                    result = (f"Staged for the user's approval as {out['action']['id']}: nothing has been done yet. "
                              "Tell the user it is waiting for them to Allow or Deny.")
                else:
                    result = out["result"]
                steps.append({"tool": name, "args": args, "status": out["status"],
                              "result": (result or "")[:300]})
                messages.append({"role": "tool", "tool_call_id": call.get("id") or name, "content": result})
        else:
            answer = answer or "I couldn't finish within the step limit. Try asking a narrower question."
        if not answer and actions:
            answer = "This needs your permission: Allow or Deny the action below."
        meta = {"sources": sources, "steps": steps, "actions": actions, "provider": last.get("provider"),
                "model": last.get("model"), "fallback_reason": last.get("fallback_reason"),
                "context_tokens": ctx_tokens, "seconds": round(time.monotonic() - started, 2),
                "usage": last.get("usage")}
        self.memory.add(conv, "user", question)
        message_id = self.memory.add(conv, "assistant", answer, meta)
        return {"conversation_id": conv, "message_id": message_id, "answer": answer, **meta}

    def resolve_action(self, action_id: str, allow: bool) -> dict:
        out = self.tools.allow(action_id) if allow else self.tools.deny(action_id)
        return {"action_id": action_id, "allowed": allow, **out}
