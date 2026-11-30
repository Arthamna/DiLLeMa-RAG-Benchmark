"""Download C4 realnewslike, Wikipedia 20231101.en and NQ-open, and write benchmark inputs.

Outputs (one folder per dataset under ``output_dir``):

* ``c4-realnewslike/``: ``raw/``, ``db.jsonl``, ``eval.jsonl``, ``manifest.json``
* ``wikipedia-20231101-en/``: ``raw/``, ``db.jsonl``, ``eval.jsonl``, ``manifest.json``
* ``nq-open/``: ``NQ-open.dev.jsonl``, ``questions.jsonl``, ``corpus.jsonl``, ``manifest.json``

Document lines are ``{"id", "title", "text"}``. The Wikipedia shards live in
``wikipedia-20231101-en/raw`` and NQ-open reuses them for its corpus.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import logging
import re
import unicodedata
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

LOGGER = logging.getLogger("download_datasets")

C4_DIR = "c4-realnewslike"
WIKI_DIR = "wikipedia-20231101-en"
NQ_DIR = "nq-open"
C4_TRAIN_SHARDS = 512
WIKI_SHARDS = 41
NQ_CORPUS_STRATEGIES = ("answer-filtered",)

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours
s t did does many much name named called first last new get got made make one two three year years
time times
""".split())


# --------------------------------------------------------------------------- helpers

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(text: str) -> str:
    """Casefolded word tokens joined by single spaces (answer matching form)."""

    value = unicodedata.normalize("NFKC", text or "").casefold()
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))


def keywords(text: str) -> set[str]:
    return {token for token in normalize(text).split() if len(token) > 1 and token not in STOPWORDS}


def hash_fraction(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def parse_shards(value: Any, total: int) -> list[int]:
    """``"0-3"``, ``"0,2,5"``, ``3``, ``"all"`` → sorted shard numbers."""

    if value is None:
        raise ValueError("Shard selection is empty")
    raw = str(value).strip().casefold()
    if raw == "all":
        return list(range(total))
    shards: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(item) for item in part.split("-", 1))
            shards.update(range(start, end + 1))
        else:
            shards.add(int(part))
    if not shards or min(shards) < 0 or max(shards) >= total:
        raise ValueError(f"Shard selection {value!r} must be inside 0-{total - 1}")
    return sorted(shards)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    partial.replace(path)
    return count


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- remote files

def resolve_revision(repo: str, revision: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo, revision=revision).sha


def hf_download(repo: str, filename: str, revision: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    LOGGER.info("Download %s/%s", repo, filename)
    return Path(hf_hub_download(
        repo_id=repo, filename=filename, repo_type="dataset", revision=revision, local_dir=str(local_dir),
    ))


def url_download(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        return target
    LOGGER.info("Download %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": "rag-benchmark-downloader"})
    partial = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            handle.write(block)
    partial.replace(target)
    return target


def c4_train_file(shard: int) -> str:
    return f"realnewslike/c4-train.{shard:05d}-of-{C4_TRAIN_SHARDS:05d}.json.gz"


C4_VALIDATION_FILE = "realnewslike/c4-validation.00000-of-00001.json.gz"


def wiki_file(shard: int) -> str:
    return f"20231101.en/train-{shard:05d}-of-{WIKI_SHARDS:05d}.parquet"


# --------------------------------------------------------------------------- readers

def iter_c4(path: Path, prefix: str) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            yield {"id": f"{prefix}-{line_number:07d}", "title": str(row.get("url") or ""),
                   "text": str(row.get("text") or "")}


def iter_wiki(path: Path, batch_size: int = 2048) -> Iterator[dict]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=["id", "title", "text"], batch_size=batch_size):
        for row in batch.to_pylist():
            yield {"id": f"wiki-{row['id']}", "title": str(row.get("title") or ""),
                   "text": str(row.get("text") or "")}


def wiki_row_count(paths: list[Path]) -> int:
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


# --------------------------------------------------------------------------- selection (pure)

def select_c4(train_docs: Iterable[dict], validation_docs: Iterable[dict], *, max_db_docs: int,
              max_eval_docs: int, seed: int, min_chars: int) -> tuple[list[dict], list[dict]]:
    db: list[dict] = []
    for doc in train_docs:
        if len(doc["text"]) < min_chars:
            continue
        db.append(doc)
        if len(db) >= max_db_docs:
            break
    candidates = [doc for doc in validation_docs if len(doc["text"]) >= min_chars]
    chosen = set(sorted((doc["id"] for doc in candidates), key=lambda key: hash_fraction(seed, key))[:max_eval_docs])
    evaluation = [doc for doc in candidates if doc["id"] in chosen]
    return db, evaluation


def select_wikipedia(docs: Iterable[dict], *, max_db_docs: int, max_eval_docs: int, eval_percent: float,
                     seed: int, min_chars: int) -> tuple[list[dict], list[dict]]:
    db: list[dict] = []
    evaluation: list[dict] = []
    rate = eval_percent / 100.0
    for doc in docs:
        if len(doc["text"]) < min_chars:
            continue
        if hash_fraction(seed, doc["id"]) < rate:
            if len(evaluation) < max_eval_docs:
                evaluation.append(doc)
        elif len(db) < max_db_docs:
            db.append(doc)
        if len(db) >= max_db_docs and len(evaluation) >= max_eval_docs:
            break
    return db, evaluation


@dataclass
class _Question:
    index: int
    question: str
    answers: list[str]
    normalized_answers: list[str]
    keywords: set[str]
    heap: list = field(default_factory=list)


def load_nq_questions(path: Path, max_questions: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows.append({"question": str(row["question"]), "answer": [str(item) for item in row["answer"]]})
    return rows[:max_questions] if max_questions else rows


def select_answer_filtered(questions: list[dict], articles: Iterable[dict], *, docs_per_question: int,
                           distractor_docs: int, total_articles: int, seed: int, answer_search_chars: int,
                           progress_every: int = 200000) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """Answer-filtered Wikipedia corpus for NQ-open.

    An article is a candidate for a question when its title shares a keyword with
    the question. A candidate is kept when its first ``answer_search_chars``
    characters contain a normalized answer string as whole words. Each question
    keeps the ``docs_per_question`` candidates with the largest title overlap.
    Seeded random articles are added as distractors.
    """

    state = [
        _Question(index, row["question"], row["answer"],
                  [answer for answer in (normalize(item) for item in row["answer"]) if answer],
                  keywords(row["question"]))
        for index, row in enumerate(questions)
    ]
    by_keyword: dict[str, list[_Question]] = defaultdict(list)
    for item in state:
        for token in item.keywords:
            by_keyword[token].append(item)
    distractor_rate = min(1.0, distractor_docs / total_articles) if total_articles else 0.0
    distractors: dict[str, dict] = {}
    scanned = 0
    for article in articles:
        scanned += 1
        if progress_every and scanned % progress_every == 0:
            LOGGER.info("Scanned %d/%d articles", scanned, total_articles)
        if not article["text"].strip():
            continue
        if len(distractors) < distractor_docs and hash_fraction(seed, article["id"]) < distractor_rate:
            distractors[article["id"]] = article
        title_tokens = keywords(article["title"])
        candidates = {id(item): item for token in title_tokens for item in by_keyword.get(token, ())}
        if not candidates:
            continue
        padded = f" {normalize(article['text'][:answer_search_chars])} "
        for item in candidates.values():
            if not any(f" {answer} " in padded for answer in item.normalized_answers):
                continue
            overlap = len(title_tokens & item.keywords)
            # Larger overlap first, then shorter (more specific) titles, then a stable id order.
            key = (overlap, -len(title_tokens), -hash_fraction(seed, article["id"]))
            entry = (key, article["id"], article)
            if len(item.heap) < docs_per_question:
                heapq.heappush(item.heap, entry)
            elif entry[0] > item.heap[0][0]:
                heapq.heapreplace(item.heap, entry)
    selected: dict[str, dict] = {}
    question_rows = []
    for item in state:
        gold = sorted(item.heap, reverse=True)
        for _, article_id, article in gold:
            selected[article_id] = article
        question_rows.append({
            "id": f"nq-open-dev-{item.index:04d}",
            "question": item.question,
            "answer": item.answers,
            "answer_in_corpus": bool(gold),
            "gold_doc_ids": [article_id for _, article_id, _ in gold],
            # Title keywords shared with the question by the best article (1 is a weak match).
            "best_title_overlap": gold[0][0][0] if gold else 0,
        })
    for article_id, article in distractors.items():
        selected.setdefault(article_id, article)
    corpus = [selected[key] for key in sorted(selected)]
    covered = sum(row["answer_in_corpus"] for row in question_rows)
    stats = {
        "questions": len(question_rows),
        "answer_coverage": covered / len(question_rows) if question_rows else 0.0,
        "questions_with_answer_doc": covered,
        "answer_coverage_title_overlap_2": (
            sum(row["best_title_overlap"] >= 2 for row in question_rows) / len(question_rows) if question_rows else 0.0),
        "answer_documents": len({key for row in question_rows for key in row["gold_doc_ids"]}),
        "distractor_documents": len(distractors),
        "corpus_documents": len(corpus),
        "scanned_articles": scanned,
    }
    return corpus, question_rows, stats


# --------------------------------------------------------------------------- dataset jobs

def _file_records(paths: list[Path], root: Path) -> list[dict]:
    return [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
             "sha256": sha256_file(path)} for path in paths]


def download_c4(config: dict, output: Path, seed: int) -> dict:
    target = output / C4_DIR
    raw = target / "raw"
    repo = config.get("repo", "allenai/c4")
    revision = resolve_revision(repo, str(config.get("revision", "main")))
    shards = parse_shards(config.get("train_shards", "0-1"), C4_TRAIN_SHARDS)
    train_paths = [hf_download(repo, c4_train_file(shard), revision, raw) for shard in shards]
    validation_path = hf_download(repo, C4_VALIDATION_FILE, revision, raw)

    def train_docs():
        for shard, path in zip(shards, train_paths):
            yield from iter_c4(path, f"c4-train-{shard:05d}")

    db, evaluation = select_c4(
        train_docs(), iter_c4(validation_path, "c4-validation"),
        max_db_docs=int(config.get("max_db_docs", 50000)), max_eval_docs=int(config.get("max_eval_docs", 1000)),
        seed=seed, min_chars=int(config.get("min_chars", 200)),
    )
    manifest = {
        "dataset": "c4_realnewslike", "task": "lm", "created_at": _now(),
        "source": {"repo": repo, "config": "realnewslike", "revision": revision},
        "train_shards": shards, "seed": seed, "settings": config,
        "db_documents": write_jsonl(target / "db.jsonl", db),
        "eval_documents": write_jsonl(target / "eval.jsonl", evaluation),
        "files": _file_records(train_paths + [validation_path], target),
    }
    write_json(target / "manifest.json", manifest)
    return manifest


def _wiki_paths(repo: str, revision: str, shards: list[int], output: Path) -> list[Path]:
    raw = output / WIKI_DIR / "raw"
    return [hf_download(repo, wiki_file(shard), revision, raw) for shard in shards]


def download_wikipedia(config: dict, output: Path, seed: int) -> dict:
    target = output / WIKI_DIR
    repo = config.get("repo", "wikimedia/wikipedia")
    revision = resolve_revision(repo, str(config.get("revision", "main")))
    shards = parse_shards(config.get("shards", "0"), WIKI_SHARDS)
    paths = _wiki_paths(repo, revision, shards, output)

    def docs():
        for path in paths:
            yield from iter_wiki(path)

    db, evaluation = select_wikipedia(
        docs(), max_db_docs=int(config.get("max_db_docs", 50000)),
        max_eval_docs=int(config.get("max_eval_docs", 1000)),
        eval_percent=float(config.get("eval_percent", 1)), seed=seed, min_chars=int(config.get("min_chars", 200)),
    )
    manifest = {
        "dataset": "wikipedia_en", "task": "lm", "created_at": _now(),
        "source": {"repo": repo, "config": "20231101.en", "revision": revision},
        "shards": shards, "seed": seed, "settings": config,
        "db_documents": write_jsonl(target / "db.jsonl", db),
        "eval_documents": write_jsonl(target / "eval.jsonl", evaluation),
        "files": _file_records(paths, target),
    }
    write_json(target / "manifest.json", manifest)
    return manifest


def download_nq_open(config: dict, wiki_config: dict, output: Path, seed: int) -> dict:
    strategy = str(config.get("corpus", "answer-filtered"))
    if strategy not in NQ_CORPUS_STRATEGIES:
        raise ValueError(f"nq_open.corpus must be one of {NQ_CORPUS_STRATEGIES}, got {strategy!r}")
    target = output / NQ_DIR
    questions_path = url_download(str(config["url"]), target / "NQ-open.dev.jsonl")
    max_questions = config.get("max_questions")
    questions = load_nq_questions(questions_path, int(max_questions) if max_questions else None)
    repo = wiki_config.get("repo", "wikimedia/wikipedia")
    revision = resolve_revision(repo, str(wiki_config.get("revision", "main")))
    shards = parse_shards(config.get("wiki_shards", "all"), WIKI_SHARDS)
    paths = _wiki_paths(repo, revision, shards, output)

    def articles():
        for path in paths:
            LOGGER.info("Scan %s", path.name)
            yield from iter_wiki(path)

    corpus, question_rows, stats = select_answer_filtered(
        questions, articles(), docs_per_question=int(config.get("docs_per_question", 5)),
        distractor_docs=int(config.get("distractor_docs", 20000)), total_articles=wiki_row_count(paths),
        seed=seed, answer_search_chars=int(config.get("answer_search_chars", 20000)),
    )
    write_jsonl(target / "corpus.jsonl", corpus)
    write_jsonl(target / "questions.jsonl", question_rows)
    manifest = {
        "dataset": "nq_open", "task": "qa", "created_at": _now(),
        "source": {"url": config["url"], "sha256": sha256_file(questions_path)},
        "corpus_source": {"repo": repo, "config": "20231101.en", "revision": revision, "shards": shards},
        "corpus_strategy": strategy, "seed": seed, "settings": config, "stats": stats,
        "notes": [
            "NQ-open answers come from Wikipedia 2018; the corpus is Wikipedia 2023-11-01.",
            "answer_in_corpus only counts answer-filtered articles, so it is a lower bound.",
        ],
    }
    write_json(target / "manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- CLI

DATASET_CHOICES = ("c4-realnewslike", "wikipedia-en", "nq-open", "all")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default="all")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--output", type=Path, help="Override output_dir from the configuration")
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    base = args.config.resolve().parent
    output = (args.output or (base / str(config.get("output_dir", "../dataset")))).resolve()
    seed = int(config.get("seed", 42))
    selected = DATASET_CHOICES[:-1] if args.dataset == "all" else (args.dataset,)
    results = {}
    if "c4-realnewslike" in selected:
        results["c4-realnewslike"] = download_c4(config.get("c4_realnewslike") or {}, output, seed)
    if "wikipedia-en" in selected:
        results["wikipedia-en"] = download_wikipedia(config.get("wikipedia_en") or {}, output, seed)
    if "nq-open" in selected:
        results["nq-open"] = download_nq_open(
            config.get("nq_open") or {}, config.get("wikipedia_en") or {}, output, seed)
    summary = {name: {key: value for key, value in result.items() if key != "files"} for name, result in results.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
