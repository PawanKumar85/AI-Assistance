"""Offline fakes: a bag-of-words embedder (no model download) and a scripted model (no LLM server)."""

import hashlib
import re
from typing import List

import numpy as np
import pytest

from assistant.agent import Assistant
from assistant.documents import DocumentStore
from assistant.embeddings import Embedder
from assistant.memory import Memory
from assistant.tools import Toolbox, ToolContext, builtin_tools

DIM = 64


def bag_of_words(texts: List[str]) -> np.ndarray:
    out = np.zeros((len(texts), DIM), dtype="float32")
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    return out


class ScriptedRouter:
    """Returns the queued replies in order; records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, hard=False):
        self.calls.append({"messages": messages, "tools": tools, "hard": hard})
        reply = self.replies.pop(0)
        return {"message": reply, "usage": {}, "provider": "local", "model": "fake", "fallback_reason": None}

    def status(self):
        return [{"provider": "local", "model": "fake", "up": True}]

    def close(self):
        pass


def answer(text):
    return {"role": "assistant", "content": text}


def tool_call(name, args, call_id="c1"):
    import json
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture
def embedder(tmp_path):
    return Embedder("fake-model", tmp_path / "emb.db", encode_fn=bag_of_words)


@pytest.fixture
def docs(tmp_path, embedder):
    return DocumentStore(tmp_path / "a.db", embedder)


@pytest.fixture
def make_assistant(tmp_path, docs):
    def make(replies):
        router = ScriptedRouter(replies)
        bot = Assistant(router, Toolbox(builtin_tools(), ToolContext(docs=docs)), docs, Memory(tmp_path / "a.db"))
        return bot, router
    return make
