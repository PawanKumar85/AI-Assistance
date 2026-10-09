"""Token-efficient context: the step between retrieval and the model.

1. Overlap removal: every line is fingerprinted (SHA-1 of its normalised text); a line an earlier passage already gave
   is not repeated, and a passage with nothing new left is dropped (overlapping chunks repeat their boundary).
2. Compression: each passage keeps its most relevant lines for the question (scored by shared terms, always keeping
   its first line), within one token budget for the whole context. "List all / summary" questions are not cut.

The model gets the right context instead of more context: fewer tokens, lower cost, faster answers, less noise.
"""

import hashlib
import re
from typing import Dict, List, Tuple

from .retrieval import tokens

BUDGET_TOKENS = 1600
LINES_PER_PASSAGE = 10
WANTS_ALL = re.compile(r"\b(all|every|list|everything|complete|full|summary|summari[sz]e|overview|how many)\b", re.I)


def _fp(line: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", line.strip().lower()).encode("utf-8")).hexdigest()


def _lines(text: str) -> List[str]:
    """Lines, with long paragraphs split into sentences so a passage can keep only its relevant ones."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) > 240:
            out.extend(s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s.strip())
        else:
            out.append(line)
    return out


def compress(question: str, passages: List[dict], budget_tokens: int = BUDGET_TOKENS) -> Tuple[List[dict], Dict[str, int]]:
    """passages: [{"text", ...}] in rank order. Returns (compressed passages, {"before", "after"} token estimates)."""
    q_terms = set(tokens(question))
    keep_all = bool(WANTS_ALL.search(question))
    budget = budget_tokens * 4  # about 4 characters a token
    seen: set = set()
    out, used, before = [], 0, 0
    for p in passages:
        text = p.get("text") or ""
        before += len(text)
        lines = _lines(text)
        if not lines:
            continue
        head, body = lines[0], [ln for ln in lines[1:] if _fp(ln) not in seen]
        if not keep_all and len(body) > LINES_PER_PASSAGE:
            score = lambda ln: sum(1 for t in set(tokens(ln)) if t in q_terms)
            best = sorted(range(len(body)), key=lambda i: -score(body[i]))[:LINES_PER_PASSAGE]
            body = [body[i] for i in sorted(best)]  # the best lines, in their original order
        kept = ([head] if _fp(head) not in seen else []) + body
        if not kept:
            continue  # nothing new in this passage
        new_text = "\n".join(kept)
        if used + len(new_text) > budget and out:
            room = budget - used
            if room < 200:
                break
            new_text = new_text[:room].rsplit("\n", 1)[0]  # cut at a line, never mid-fact
        seen.update(_fp(ln) for ln in kept)
        used += len(new_text)
        out.append({**p, "text": new_text})
    return out, {"before": before // 4, "after": used // 4}
