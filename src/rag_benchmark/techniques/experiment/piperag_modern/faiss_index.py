"""Port of vendored ``src/data/train_faiss_index.py`` and ``populate_faiss_index.py`` (PORT.md C6).

Single-shard CPU version of the same steps: ``index_factory(dim, type, METRIC_L2)``,
``train`` on float32 embeddings, ``add_with_ids`` with ids ``0..n-1``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _load_embeddings(spec_path: Path, limit: float = np.inf) -> np.ndarray:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base_dir = spec_path.parent
    shards = []
    total = 0
    for shard in spec:
        shards.append(np.load(base_dir / shard["embeddings"], mmap_mode="r"))
        total += shards[-1].shape[0]
        if total > limit:
            break
    embeddings = np.empty((total, shards[0].shape[1]), dtype=np.float32)
    n = 0
    for shard in shards:
        embeddings[n:n + shard.shape[0], :] = shard
        n += shard.shape[0]
    return embeddings


def train_index(spec_path: Path, index_type: str, output: Path, max_training_vectors: float = np.inf) -> None:
    import faiss

    embeddings = _load_embeddings(spec_path, max_training_vectors)
    index = faiss.index_factory(embeddings.shape[1], index_type, faiss.METRIC_L2)
    training = embeddings[:int(min(max_training_vectors, embeddings.shape[0])), :]
    index.train(training)
    faiss.write_index(index, str(output))


def populate_index(spec_path: Path, trained_index: Path, output_index: Path) -> int:
    import faiss

    index = faiss.read_index(str(trained_index))
    assert index.is_trained, "The index must be trained"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    added = 0
    for shard in spec:
        embs = np.load(spec_path.parent / shard["embeddings"]).astype("float32")
        index.add_with_ids(embs, np.arange(added, added + embs.shape[0]))
        added += embs.shape[0]
        assert added == index.ntotal, "Index size does not match number of vectors added"
    faiss.write_index(index, str(output_index))
    return added
