"""The assistant's exam: real questions against the sample documents, asked end to end (retrieval, tools, model)
and graded. Run it after changing the prompt, the retrieval or the model, to see whether it got better or worse:

    python -m evals.run_eval            # uses LLM_* / FALLBACK_* from .env
    python -m evals.run_eval --retrieval-only   # no model: only checks the right document is retrieved first

Grading per case: every `expect` regex matches the answer (case-insensitive), no `forbid` one does, and, when the
case names a `source`, that document is among the cited sources.
"""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.config import load_settings  # noqa: E402
from assistant.server import build  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="check retrieval without calling a model")
    args = parser.parse_args()
    spec = json.loads((ROOT / "evals" / "cases.json").read_text())
    settings = load_settings()
    with tempfile.TemporaryDirectory(prefix="assistant-eval-") as tmp:
        settings.data_dir = Path(tmp)  # a clean knowledge base every run
        bot = build(settings)
        for rel in spec["documents"]:
            path = ROOT / rel
            bot.docs.add_file(path.name, path.read_bytes())

        passed, rows = 0, []
        for case in spec["cases"]:
            started = time.monotonic()
            if args.retrieval_only:
                if not case.get("source"):
                    continue
                hits = bot.docs.search(case["question"], limit=3)
                ok = bool(hits) and case["source"] in hits[0]["title"].lower()
                detail = hits[0]["title"] if hits else "nothing retrieved"
            else:
                out = bot.ask(case["question"])
                text = out["answer"].lower()
                cited = " ".join(s["title"].lower() for s in out["sources"])
                ok = (all(re.search(p, text, re.I) for p in case.get("expect", []))
                      and not any(re.search(p, text, re.I) for p in case.get("forbid", []))
                      and (not case.get("source") or case["source"] in cited))
                detail = f"{out['provider']}: {out['answer'][:120]!r}"
            passed += ok
            rows.append(ok)
            print(f"{'PASS' if ok else 'FAIL'}  {case['id']:<14} {time.monotonic() - started:5.1f}s  {detail}")
    print(f"\n{passed} of {len(rows)} passed ({round(100 * passed / max(1, len(rows)))}%)")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
