"""Domain adaptation glue: export ITS/UniQA documents in upstream's input formats.

Nothing here changes how chunks, embeddings or indexes are computed. That is
done by the unmodified upstream scripts in ``techniques/piperag/src/data``.
This module only writes their JSONL input and the ``*.spec.json`` files their
loaders expect.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from ...shared.records import DocumentRecord

CHUNK_FILES = {"chunks": "chunks.npy", "seq2chunk": "seq2chunk.npy", "chunk2seq": "chunk2seq.npy"}


def deterministic_holdout(
    documents: list[DocumentRecord], fraction: float = 0.10, seed: int = 42,
) -> tuple[list[DocumentRecord], list[DocumentRecord]]:
    by_language: dict[str, list[DocumentRecord]] = defaultdict(list)
    for document in documents:
        by_language[document.language].append(document)
    train: list[DocumentRecord] = []
    holdout: list[DocumentRecord] = []
    for language in sorted(by_language):
        values = sorted(
            by_language[language],
            key=lambda item: hashlib.sha256(f"{seed}:{item.id}".encode()).hexdigest(),
        )
        if len(values) == 1:
            holdout_count = 1
        else:
            holdout_count = min(len(values) - 1, max(1, math.ceil(len(values) * fraction)))
        holdout.extend(values[:holdout_count])
        train.extend(values[holdout_count:])
    return train, holdout


def ordered_documents(documents: list[DocumentRecord]) -> list[DocumentRecord]:
    """Documents in upstream sequence order: line ``i`` of ``docs.jsonl`` is sequence ``i``."""

    return sorted((item for item in documents if item.text.strip()), key=lambda item: item.id)


def write_documents_jsonl(path: Path, documents: list[DocumentRecord]) -> list[str]:
    """Write ``{"text": ...}`` lines (upstream ``tokenize_and_chunk.py`` input).

    Returns the document ids in line order; line ``i`` is upstream sequence ``i``.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = ordered_documents(documents)
    with path.open("w", encoding="utf-8") as handle:
        for document in ordered:
            handle.write(json.dumps({"text": document.text}, ensure_ascii=False) + "\n")
    return [item.id for item in ordered]


def max_chunks_bound(documents: list[DocumentRecord], chunk_size: int = 64) -> int:
    """Upper bound for upstream's ``--max-chunks`` buffer.

    T5 SentencePiece pieces cover at least one character each, so a document
    yields at most ``len(text) + 1`` tokens (one for EOS). The factor 2 is a
    safety margin; the buffer is uint16 and is trimmed before saving.
    """

    total = sum((len(item.text) + 1) // chunk_size + 1 for item in documents if item.text.strip())
    return max(1, 2 * total)


def write_index_spec(directory: Path) -> Path:
    """``index.spec.json`` in upstream format (a list of shards, paths relative to the index dir)."""

    spec = [{**CHUNK_FILES, "embeddings": "embeddings.npy"}]
    path = directory / "index.spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return path


def write_eval_spec(val_dir: Path, db_dir: Path, *, eval_set: str, dbname: str, index_type: str) -> Path:
    """Test-dataset spec for ``src/evaluate_retro_realtime_retrieval.py`` (upstream format)."""

    rel_db = Path("..") / db_dir.name
    spec = {
        "eval_set": eval_set,
        "dbname": dbname,
        "index_type": index_type,
        "shards": [dict(CHUNK_FILES)],
        "neighbours": {
            "faiss_index": (rel_db / populated_index_name(index_type)).as_posix(),
            "index_spec": (rel_db / "index.spec.json").as_posix(),
        },
    }
    path = val_dir / "val.spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return path


def trained_index_name(index_type: str) -> str:
    return f"{index_type}_trained.index"


def populated_index_name(index_type: str) -> str:
    # Upstream naming, e.g. ``IVF1024,PQ64_populated.index``.
    return f"{index_type}_populated.index"
