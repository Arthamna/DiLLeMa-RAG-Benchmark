"""Retrieval-augmented perplexity for DiLLeMa on raw-text corpora (task: lm).

The protocol follows RETRO/PipeRAG chunked evaluation, with the DiLLeMa
retriever and the local Hugging Face generator:

* each evaluation document is tokenized with the generator tokenizer and cut
  to ``max_tokens_per_doc`` tokens, then split into ``chunk_tokens`` chunks;
* chunk ``i`` (``i >= 1``) is scored with the text of chunk ``i - 1`` as the
  retrieval query, so the scored tokens never enter their own query;
* the model input is ``retrieved context + separator + document prefix + chunk``
  and only the chunk tokens are scored. Chunk 0 has no retrieved context.

Perplexity depends on the tokenizer. ``bits_per_byte`` divides the total
negative log-likelihood by the UTF-8 bytes of the scored text, so it can be
compared across models with different tokenizers (for example with RETRO).
"""

from __future__ import annotations

import json
import logging
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ...shared.artifacts import _corpus_fingerprint, _now, _technique_root
from ...shared.config import collection_name
from ...shared.datasets import load_dataset
from ...shared.device import release_cuda_memory, resolve_torch_device
from ...shared.metrics import write_json, write_jsonl
from .config import PipelineConfig

LOGGER = logging.getLogger(__name__)
LM_MODES = ("retrieval", "no_retrieval")
CONTEXT_SEPARATOR = "\n\n"


@dataclass(frozen=True, slots=True)
class LMEvaluationConfig:
    chunk_tokens: int = 64
    max_tokens_per_doc: int = 1024
    context_tokens: int = 512
    max_documents: int | None = None
    modes: tuple[str, ...] = ("retrieval",)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "LMEvaluationConfig":
        value = value or {}
        modes = tuple(str(item).strip().casefold() for item in value.get("modes", ("retrieval",)))
        unknown = set(modes) - set(LM_MODES)
        if not modes or unknown:
            raise ValueError(f"lm_evaluation.modes must be a subset of {LM_MODES}")
        config = cls(
            chunk_tokens=int(value.get("chunk_tokens", 64)),
            max_tokens_per_doc=int(value.get("max_tokens_per_doc", 1024)),
            context_tokens=int(value.get("context_tokens", 512)),
            max_documents=int(value["max_documents"]) if value.get("max_documents") else None,
            modes=modes,
        )
        if config.chunk_tokens <= 0 or config.max_tokens_per_doc < config.chunk_tokens or config.context_tokens < 0:
            raise ValueError("lm_evaluation needs chunk_tokens > 0, max_tokens_per_doc >= chunk_tokens, context_tokens >= 0")
        return config

    def public_dict(self) -> dict[str, Any]:
        return {**asdict(self), "modes": list(self.modes)}


@dataclass(slots=True)
class DocumentPlan:
    id: str
    token_ids: list[int]
    spans: list[tuple[int, int]]
    scored_bytes: int
    queries: list[str] = field(default_factory=list)


def chunk_spans(length: int, chunk_tokens: int) -> list[tuple[int, int]]:
    return [(start, min(start + chunk_tokens, length)) for start in range(0, length, chunk_tokens)]


def plan_documents(documents, tokenizer, config: LMEvaluationConfig) -> list[DocumentPlan]:
    plans = []
    for document in documents:
        ids = list(tokenizer(document.text, add_special_tokens=False)["input_ids"])[: config.max_tokens_per_doc]
        if not ids:
            continue
        spans = chunk_spans(len(ids), config.chunk_tokens)
        plans.append(DocumentPlan(
            id=document.id, token_ids=ids, spans=spans,
            scored_bytes=len(tokenizer.decode(ids).encode("utf-8")),
            # Query for chunk i is chunk i-1; chunk 0 has no query.
            queries=[""] + [tokenizer.decode(ids[start:end]) for start, end in spans[:-1]],
        ))
    return plans


def build_input(context_ids: list[int], separator_ids: list[int], prefix_ids: list[int],
                target_ids: list[int]) -> tuple[list[int], int]:
    """Return the model input ids and the position of the first target token."""

    head = (context_ids + separator_ids if context_ids else []) + prefix_ids
    return head + target_ids, len(head)


def target_nll(model, input_ids: list[int], target_start: int) -> float:
    """Sum of next-token negative log-likelihoods (nats) of ``input_ids[target_start:]``."""

    import torch

    if target_start <= 0:
        raise ValueError("A target needs at least one preceding token")
    device = next(model.parameters()).device
    tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    keep = len(input_ids) - target_start + 1
    with torch.inference_mode():
        try:
            logits = model(input_ids=tensor, logits_to_keep=keep).logits
        except TypeError:
            logits = model(input_ids=tensor).logits
        logits = logits[0, -keep:-1].float()
        targets = tensor[0, target_start:]
        return float(torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item())


def _summary(rows: list[dict]) -> dict[str, Any]:
    nll = sum(row["nll_nats"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    size = sum(row["bytes"] for row in rows)
    return {
        "documents": len(rows),
        "chunks": sum(row["chunks"] for row in rows),
        "tokens": tokens,
        "bytes": size,
        "nll_nats": nll,
        "perplexity": math.exp(nll / tokens) if tokens else None,
        "bits_per_byte": nll / math.log(2) / size if size else None,
        "with_context_chunks": sum(row["with_context_chunks"] for row in rows),
    }


def _retrieve_contexts(plans, collection: str, store_root: Path, pipeline_config: PipelineConfig) -> dict:
    from .embedding import E5Embedding
    from .pipeline import RAGPipeline
    from .rerank import CrossEncoderReranker
    from .store import QdrantStore

    device = resolve_torch_device("DiLLeMa LM retrieval")
    store = QdrantStore(store_root)
    contexts: dict[tuple[str, int], dict[str, Any]] = {}
    embedder = reranker = pipeline = None
    try:
        embedder = E5Embedding(pipeline_config.embedding_model, device=device)
        reranker = CrossEncoderReranker(pipeline_config.reranker_model, device=device)
        pipeline = RAGPipeline(store, embedder, reranker, pipeline_config)
        for number, plan in enumerate(plans, 1):
            for index, query in enumerate(plan.queries):
                if not query.strip():
                    continue
                started = time.perf_counter()
                packed = pipeline.retrieve(collection, query)
                contexts[(plan.id, index)] = {
                    "text": packed.text,
                    "source_ids": list(dict.fromkeys(item.source_id for item in packed.evidence)),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            if number % 50 == 0:
                LOGGER.info("Retrieved contexts for %d/%d documents", number, len(plans))
    finally:
        store.close()
        del pipeline, reranker, embedder
        release_cuda_memory("DiLLeMa LM retrieval phase")
    return contexts


def score_plans(plans, contexts: dict, model, tokenizer, config: LMEvaluationConfig, mode: str) -> list[dict]:
    separator_ids = list(tokenizer(CONTEXT_SEPARATOR, add_special_tokens=False)["input_ids"])
    bos = getattr(tokenizer, "bos_token_id", None)
    rows = []
    for number, plan in enumerate(plans, 1):
        nll = 0.0
        tokens = 0
        with_context = 0
        sources = []
        for index, (start, end) in enumerate(plan.spans):
            context = contexts.get((plan.id, index)) if mode == "retrieval" else None
            context_ids = []
            if context and context["text"]:
                context_ids = list(tokenizer(context["text"], add_special_tokens=False)["input_ids"])[: config.context_tokens]
                with_context += 1
            prefix_ids = plan.token_ids[:start]
            if not context_ids and not prefix_ids:
                # The first token of a document needs a start token to be scored.
                prefix_ids = [bos] if bos is not None else []
            input_ids, target_start = build_input(context_ids, separator_ids, prefix_ids, plan.token_ids[start:end])
            if target_start == 0:
                # No start token is available: score from the second token.
                target_start = 1
            if target_start >= len(input_ids):
                continue
            nll += target_nll(model, input_ids, target_start)
            tokens += len(input_ids) - target_start
            sources.append(context["source_ids"] if context else [])
        rows.append({
            "id": plan.id, "mode": mode, "nll_nats": nll, "tokens": tokens, "bytes": plan.scored_bytes,
            "chunks": len(plan.spans), "with_context_chunks": with_context,
            "perplexity": math.exp(nll / tokens) if tokens else None,
            "retrieved_source_ids": sources,
        })
        if number % 50 == 0:
            LOGGER.info("Scored %d/%d documents (%s)", number, len(plans), mode)
    return rows


def run_lm_evaluate(
    dataset: str,
    index_root: Path,
    output: Path,
    source: Path,
    *,
    runtime_factory: Callable[[], Any],
    tokenizer_factory: Callable[[], Any],
    model_fingerprint: str,
    pipeline_config: PipelineConfig,
    lm_config: LMEvaluationConfig,
    technique: str = "dillema",
) -> dict[str, Any]:
    bundle = load_dataset(dataset, source)
    documents = bundle.eval_documents[: lm_config.max_documents] if lm_config.max_documents else bundle.eval_documents
    if not documents:
        raise ValueError(f"No evaluation documents for {dataset}; check eval.jsonl in {source}")
    plans = plan_documents(documents, tokenizer_factory(), lm_config)
    contexts = {}
    if "retrieval" in lm_config.modes:
        contexts = _retrieve_contexts(plans, collection_name(dataset, "en"),
                                      _technique_root(index_root, technique, dataset), pipeline_config)
    runtime = runtime_factory()
    if not hasattr(runtime, "model") or not hasattr(runtime, "tokenizer"):
        raise ValueError("DiLLeMa perplexity needs a local Hugging Face generator (generator.active: qwen)")
    rows: list[dict] = []
    try:
        for mode in lm_config.modes:
            rows.extend(score_plans(plans, contexts, runtime.model, runtime.tokenizer, lm_config, mode))
    finally:
        del runtime
        release_cuda_memory("DiLLeMa LM scoring phase")
    retrieval_ms = [value["latency_ms"] for value in contexts.values()]
    metrics = {
        "dataset": dataset, "task": "lm", "technique": technique,
        "modes": {mode: _summary([row for row in rows if row["mode"] == mode]) for mode in lm_config.modes},
        "retrieval_latency_ms_mean": sum(retrieval_ms) / len(retrieval_ms) if retrieval_ms else None,
        "comparability": "bits_per_byte is tokenizer-independent; perplexity is per generator token",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "predictions.jsonl", rows)
    write_json(output / "metrics.json", metrics)
    write_json(output / "config.json", {
        "technique": technique, "dataset": dataset, "lm_evaluation": lm_config.public_dict(),
        "pipeline": asdict(pipeline_config), "model_fingerprint": model_fingerprint,
        "context_separator": json.dumps(CONTEXT_SEPARATOR),
    })
    write_json(output / "manifest.json", {
        "schema_version": 1, "created_at": _now(), "technique": technique, "dataset": dataset, "task": "lm",
        "source": str(Path(source).resolve()), "evaluation_documents": len(plans),
        "corpus_fingerprint": _corpus_fingerprint(bundle.documents),
        "eval_fingerprint": _corpus_fingerprint(documents), "model_fingerprint": model_fingerprint,
        "python": platform.python_version(),
        "files": ["manifest.json", "predictions.jsonl", "metrics.json", "config.json"],
    })
    return metrics
