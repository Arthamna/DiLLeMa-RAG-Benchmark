"""RETRO-style chunk retrieval without the RETRO decoder (PLAN.md §2.1).

The index, the encoder, ``nprobe`` and the default query are the ones the RETRO
QA run uses (``runner._retrieval_rows``), so for the same question the chunk
ranking is the RETRO export ranking. There is no staleness: neighbours are the
matched chunk and its continuation, as in RETRO with ``staleness_offset = 0``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

QUERY_MODES = ("retro_prompt", "question")


@dataclass(slots=True)
class Retrieval:
    query: str
    chunk_ids: list[int]
    distances: list[float]
    timings: dict[str, float] = field(default_factory=dict)


class RetroChunkRetriever:
    """Search one populated FAISS index with the RETRO query and encoder."""

    def __init__(self, index: Any, encoder: Any, nprobe: int | None = 16, query_mode: str = "retro_prompt",
                 tokenizer: Any = None):
        if query_mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {QUERY_MODES}")
        self.index = index
        self.encoder = encoder
        self.query_mode = query_mode
        self.tokenizer = tokenizer
        if nprobe is not None and hasattr(index, "nprobe"):
            index.nprobe = nprobe
        if getattr(index, "d", encoder.dim) != encoder.dim:
            raise ValueError(f"Index dimension {index.d} != encoder dimension {encoder.dim}")

    @classmethod
    def open(cls, index_path, encoder, nprobe: int | None = 16, query_mode: str = "retro_prompt", tokenizer=None):
        import faiss

        return cls(faiss.read_index(str(index_path)), encoder, nprobe, query_mode, tokenizer)

    def query_text(self, question: str) -> str:
        if self.query_mode == "question":
            return question
        from ..piperag_modern.qa import build_prompt

        if self.tokenizer is None:
            from ..piperag_modern.chunking import get_tokenizer

            self.tokenizer = get_tokenizer()
        return self.tokenizer.decode(build_prompt(self.tokenizer, question)[0], skip_special_tokens=True)

    def embed(self, question: str) -> tuple[str, np.ndarray, float]:
        started = time.perf_counter()
        query = self.query_text(question)
        vector = np.asarray(self.encoder.encode_queries([query]), dtype=np.float32)
        return query, vector, (time.perf_counter() - started) * 1000

    def search(self, vector: np.ndarray, k: int) -> tuple[list[int], list[float], float]:
        started = time.perf_counter()
        distances, ids = self.index.search(vector, int(k))
        elapsed = (time.perf_counter() - started) * 1000
        pairs = [(int(i), float(d)) for i, d in zip(ids[0], distances[0]) if int(i) >= 0]
        return [i for i, _ in pairs], [d for _, d in pairs], elapsed

    def retrieve(self, question: str, k: int) -> Retrieval:
        """Timed path used by the generator: one query embedding, one top-``k`` search."""

        query, vector, embed_ms = self.embed(question)
        ids, distances, search_ms = self.search(vector, k)
        return Retrieval(query, ids, distances, {
            "embedding_latency_ms": round(embed_ms, 3),
            "search_latency_ms": round(search_ms, 3),
            "retrieval_latency_ms": round(embed_ms + search_ms, 3),
        })
