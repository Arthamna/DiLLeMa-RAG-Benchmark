"""Export a small, fixed ITS sample for the equivalence golden set (host environment).

Writes ``docs.jsonl`` (index corpus), ``holdout.jsonl`` (perplexity set) and
``questions.jsonl`` into ``--work``. ``golden_legacy.py`` then runs the vendored
upstream scripts on them under ``transformers==4.21.0``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ....shared.datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="its")
    parser.add_argument("--source", type=Path, default=Path("dataset/langchain-chatbot-main/dataset"))
    parser.add_argument("--work", type=Path, default=Path("artifacts/experiment/golden"))
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--docs", type=int, default=12)
    parser.add_argument("--holdout", type=int, default=3)
    parser.add_argument("--questions", type=int, default=6)
    args = parser.parse_args()

    bundle = load_dataset(args.dataset, args.source)
    documents = sorted((item for item in bundle.documents if 0 < len(item.text) <= args.max_chars), key=lambda item: item.id)
    if len(documents) < args.docs + args.holdout:
        raise SystemExit(f"only {len(documents)} documents of at most {args.max_chars} characters")
    corpus, holdout = documents[:args.docs], documents[args.docs:args.docs + args.holdout]
    questions = sorted(bundle.questions_for_split("test"), key=lambda item: item.id)[:args.questions]
    args.work.mkdir(parents=True, exist_ok=True)
    for name, rows in (("docs.jsonl", [{"id": d.id, "text": d.text} for d in corpus]),
                       ("holdout.jsonl", [{"id": d.id, "text": d.text} for d in holdout]),
                       ("questions.jsonl", [{"question": q.question} for q in questions])):
        (args.work / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"docs": len(corpus), "holdout": len(holdout), "questions": len(questions),
                      "chars": sum(len(d.text) for d in corpus)}))


if __name__ == "__main__":
    main()
