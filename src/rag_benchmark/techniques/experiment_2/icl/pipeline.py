"""RetroICLPipeline: RETRO retrieval -> evidence text -> DiLLeMa prompt -> swappable instruct LLM (PLAN.md §2.3).

The prompt is ``dillema.generation.base_prompt`` and the runtime is the one the
DiLLeMa run builds from the same ``generator`` profile, so retrieval and context
packing are the only differences from DiLLeMa.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from ....shared.records import RetrievedEvidence, TechniqueResult
from ...dillema.generation import base_prompt
from .context import ContextPacker
from .retriever import RetroChunkRetriever

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CollectionResources:
    retriever: RetroChunkRetriever
    packer: ContextPacker
    # (chunk_ids, distances, used_by_generator) -> document-level evidence for recall@k / MRR / nDCG
    evidence: Callable[[list[int], list[float], int], list[RetrievedEvidence]]


class RetroICLPipeline:
    def __init__(self, name: str, resources: dict[str, CollectionResources], runtime: Any, k: int = 2,
                 export_neighbours: int = 100, reranker: Any = None, rerank_candidates: int = 40,
                 total: int | None = None, log_every: int = 10):
        if k <= 0:
            raise ValueError("k must be positive")
        self.name = name
        self.resources = resources
        self.runtime = runtime
        self.k = int(k)
        self.export_neighbours = int(export_neighbours)
        self.reranker = reranker
        self.rerank_candidates = int(rerank_candidates)
        self.total = total
        self.log_every = max(1, int(log_every))
        self.answered = 0
        self.started = time.perf_counter()

    def _progress(self, latency_ms: float) -> None:
        self.answered += 1
        if self.answered == 1 or self.answered % self.log_every == 0 or self.answered == self.total:
            elapsed = time.perf_counter() - self.started
            LOGGER.info("%s %d/%s answered (%.1fs elapsed, last %.0f ms)", self.name, self.answered,
                        self.total if self.total is not None else "?", elapsed, latency_ms)

    def _context_tokens(self, prompt: str) -> int | None:
        tokenizer = getattr(self.runtime, "tokenizer", None)
        if tokenizer is None:
            return None
        try:
            return len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        except Exception:  # tokenizer shape differs across backends; the count is diagnostic only
            return None

    def _select(self, res: CollectionResources, question: str) -> tuple[list[int], list[float], dict[str, Any]]:
        if self.reranker is None:
            hit = res.retriever.retrieve(question, self.k)
            return hit.chunk_ids, hit.distances, {**hit.timings, "query": hit.query}
        hit = res.retriever.retrieve(question, max(self.rerank_candidates, self.k))
        started = time.perf_counter()
        texts = [res.packer.neighbour(cid, rank).text for rank, cid in enumerate(hit.chunk_ids, 1)]
        scores = self.reranker.score(question, texts)
        order = sorted(range(len(hit.chunk_ids)), key=lambda i: scores[i], reverse=True)[:self.k]
        rerank_ms = (time.perf_counter() - started) * 1000
        return ([hit.chunk_ids[i] for i in order], [hit.distances[i] for i in order],
                {**hit.timings, "query": hit.query, "rerank_latency_ms": round(rerank_ms, 3),
                 "rerank_scores_used": [float(scores[i]) for i in order]})

    def answer(self, collection: str, question: str) -> TechniqueResult:
        res = self.resources[collection]
        chunk_ids, distances, diagnostics = self._select(res, question)
        packed = res.packer.pack(chunk_ids)
        prompt = base_prompt(question, packed.text)
        started = time.perf_counter()
        prediction = self.runtime.generate_prompt(prompt) if packed.text else ""
        generation_ms = (time.perf_counter() - started) * 1000

        # Retrieval metrics use the same export depth as the RETRO run; this search is outside the timed path.
        _, vector, _ = res.retriever.embed(question)
        export_ids, export_distances, _ = res.retriever.search(vector, self.export_neighbours)
        evidence = res.evidence(export_ids, export_distances, self.k)

        diagnostics.update(packed.diagnostics)
        diagnostics.update({
            "generation_latency_ms": round(generation_ms, 3),
            "k": self.k,
            "generator_chunk_ids": [int(i) for i in chunk_ids],
            "generator_distances": [float(d) for d in distances],
            "generator_documents": sorted({n.document for n in packed.neighbours}),
            "prompt_tokens": self._context_tokens(prompt),
            "export_chunks": len(export_ids),
            "top_chunk_ids": export_ids[:10],
            "query_mode": res.retriever.query_mode,
            "context_source": res.packer.source,
            "reranked": self.reranker is not None,
        })
        self._progress(timed_latency(diagnostics))
        return TechniqueResult(prediction=prediction, context=packed.text, evidence=evidence, diagnostics=diagnostics)


TIMED_STAGES = ("embedding_latency_ms", "search_latency_ms", "rerank_latency_ms", "context_latency_ms",
                "generation_latency_ms")


def timed_latency(diagnostics: dict[str, Any]) -> float:
    """End-to-end latency of the answer path (the DiLLeMa runner sums its stages the same way)."""

    return round(sum(float(diagnostics.get(key) or 0.0) for key in TIMED_STAGES), 3)
