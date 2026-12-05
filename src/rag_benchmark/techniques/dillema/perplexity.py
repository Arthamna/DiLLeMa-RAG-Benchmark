"""Retrieval-augmented perplexity for DiLLeMa on raw-text corpora (task: lm).

The protocol follows RETRO/PipeRAG chunked evaluation, with the DiLLeMa
retriever and the local Hugging Face generator:

* each evaluation document is tokenized with the generator tokenizer and cut
  to ``max_tokens_per_doc`` tokens, then split into ``chunk_tokens`` chunks;
* chunk ``i`` (``i >= 1``) is scored with the text of chunk ``i - 1`` as the
  retrieval query, so the scored tokens never enter their own query;
* the model input is ``retrieved context + separator + document prefix + chunk``
  and only the chunk tokens are scored. Chunk 0 has no retrieved context.

Long runs are resumable. Retrieval results and scored documents are appended
to ``<output>/_resume`` while the run is in progress. A restarted run with the
same dataset, index, tokenizer and configuration skips the work that is already
in those files.

Perplexity depends on the tokenizer. ``bits_per_byte`` divides the total
negative log-likelihood by the UTF-8 bytes of the scored text, so it can be
compared across models with different tokenizers (for example with RETRO).
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import time
from array import array
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ...shared.artifacts import _corpus_fingerprint, _now, _technique_root
from ...shared.config import collection_name
from ...shared.datasets import load_dataset
from ...shared.device import release_cuda_memory, resolve_torch_device
from ...shared.metrics import write_json, write_jsonl
from .config import PipelineConfig
from .latency import LatencyConfig, run_latency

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
    latency: LatencyConfig = field(default_factory=LatencyConfig)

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
            latency=LatencyConfig.from_dict(value.get("latency")),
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


def _memory_text() -> str:
    try:
        import psutil
    except ImportError:
        return ""
    rss = psutil.Process().memory_info().rss / 2**30
    available = psutil.virtual_memory().available / 2**30
    return f", RSS {rss:.1f} GiB, system RAM available {available:.1f} GiB"


class _Progress:
    """Log progress with rate, ETA and memory at most once per ``every_s`` seconds."""

    def __init__(self, label: str, total: int, every_s: float = 60.0):
        self.label, self.total, self.every_s = label, total, every_s
        self.done = 0
        self.started = self.last = time.perf_counter()

    def step(self) -> None:
        self.done += 1
        now = time.perf_counter()
        if self.done != self.total and now - self.last < self.every_s:
            return
        self.last = now
        rate = self.done / max(now - self.started, 1e-9)
        eta = (self.total - self.done) / rate if rate else float("inf")
        LOGGER.info("%s: %d/%d (%.1f%%), %.2f/s, ETA %.1f h%s", self.label, self.done, self.total,
                    100 * self.done / max(self.total, 1), rate, eta / 3600, _memory_text())


def _load_resumable(path: Path) -> list[dict]:
    """Read an append-only JSONL file. A last line cut by a crash is removed from the file."""

    if not path.is_file():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):
        LOGGER.warning("Dropping an incomplete last line in %s", path)
        with path.open("r+b") as handle:
            handle.truncate(end)
        data = data[:end]
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _prepare_resume_file(path: Path, key: dict[str, Any]) -> None:
    """Keep ``path`` only when it was written for the same ``key``."""

    meta = path.with_suffix(".meta.json")
    if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")) != key:
        LOGGER.info("Resume file %s belongs to another configuration; starting it again", path)
        path.unlink(missing_ok=True)
    elif not meta.is_file():
        path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(key, sort_keys=True, indent=2), encoding="utf-8")


def _check_store(store, collection: str) -> None:
    if not store.client.collection_exists(collection):
        where = os.getenv("QDRANT_URL", "").strip() or str(store.index_root / "qdrant")
        raise FileNotFoundError(
            f"Qdrant collection {collection!r} not found in {where}. Run the index stage first "
            "(STAGE=all), also after you change QDRANT_URL.")
    points = store.count(collection)
    if not os.getenv("QDRANT_URL", "").strip() and points > 20_000:
        LOGGER.warning(
            "Local Qdrant mode with %d points. Local mode keeps every point in Python memory and "
            "scans all of them for each query, so RAM and time per query grow with the corpus. "
            "For C4 or Wikipedia, start the Qdrant server (docker compose --profile qdrant up -d qdrant), "
            "set QDRANT_URL=http://localhost:6333 and index again.", points)


def _retrieve_contexts(plans, collection: str, store_root: Path, pipeline_config: PipelineConfig,
                       tokenizer, context_tokens: int, cache_path: Path) -> dict:
    """Retrieve the context of every chunk query and append each result to ``cache_path``.

    A context is kept as at most ``context_tokens`` generator token ids, which is
    all that scoring uses.
    """

    contexts: dict[tuple[str, int], dict[str, Any]] = {}
    for row in _load_resumable(cache_path):
        contexts[(row["id"], row["chunk"])] = {
            "context_ids": array("i", row["context_ids"]),
            "source_ids": row["source_ids"], "latency_ms": row["latency_ms"],
        }
    pending = [(plan.id, index, query) for plan in plans for index, query in enumerate(plan.queries)
               if query.strip() and (plan.id, index) not in contexts]
    LOGGER.info("DiLLeMa LM retrieval: %d queries, %d from %s, %d to run",
                len(contexts) + len(pending), len(contexts), cache_path, len(pending))
    if not pending:
        return contexts

    from .embedding import E5Embedding
    from .pipeline import RAGPipeline
    from .rerank import CrossEncoderReranker
    from .store import QdrantStore

    device = resolve_torch_device("DiLLeMa LM retrieval")
    store = QdrantStore(store_root)
    embedder = reranker = pipeline = None
    try:
        _check_store(store, collection)
        embedder = E5Embedding(pipeline_config.embedding_model, device=device)
        reranker = CrossEncoderReranker(pipeline_config.reranker_model, device=device)
        pipeline = RAGPipeline(store, embedder, reranker, pipeline_config)
        progress = _Progress("Retrieved", len(pending))
        with cache_path.open("a", encoding="utf-8", newline="\n") as sink:
            for doc_id, index, query in pending:
                started = time.perf_counter()
                packed = pipeline.retrieve(collection, query)
                latency = round((time.perf_counter() - started) * 1000, 3)
                ids = (list(tokenizer(packed.text, add_special_tokens=False)["input_ids"])[:context_tokens]
                       if packed.text else [])
                sources = list(dict.fromkeys(item.source_id for item in packed.evidence))
                sink.write(json.dumps({"id": doc_id, "chunk": index, "context_ids": ids,
                                       "source_ids": sources, "latency_ms": latency}) + "\n")
                sink.flush()
                contexts[(doc_id, index)] = {"context_ids": array("i", ids), "source_ids": sources,
                                             "latency_ms": latency}
                progress.step()
    finally:
        store.close()
        del pipeline, reranker, embedder
        release_cuda_memory("DiLLeMa LM retrieval phase")
    return contexts


def score_plans(plans, contexts: dict, model, tokenizer, config: LMEvaluationConfig, mode: str, *,
                done: set[str] | frozenset = frozenset(), sink=None) -> list[dict]:
    """Score every plan not in ``done``. Each new row is also written to ``sink`` when given."""

    separator_ids = list(tokenizer(CONTEXT_SEPARATOR, add_special_tokens=False)["input_ids"])
    bos = getattr(tokenizer, "bos_token_id", None)
    rows = []
    todo = [plan for plan in plans if plan.id not in done]
    progress = _Progress(f"Scored documents ({mode})", len(todo))
    for plan in todo:
        nll = 0.0
        tokens = 0
        with_context = 0
        sources = []
        for index, (start, end) in enumerate(plan.spans):
            context = contexts.get((plan.id, index)) if mode == "retrieval" else None
            context_ids = list(context["context_ids"]) if context else []
            if context_ids:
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
        row = {
            "id": plan.id, "mode": mode, "nll_nats": nll, "tokens": tokens, "bytes": plan.scored_bytes,
            "chunks": len(plan.spans), "with_context_chunks": with_context,
            "perplexity": math.exp(nll / tokens) if tokens else None,
            "retrieved_source_ids": sources,
        }
        rows.append(row)
        if sink is not None:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
        progress.step()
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
    bundle=None,
    corpus_fingerprint: str | None = None,
    latency_runs: int = 5,
) -> dict[str, Any]:
    bundle = bundle if bundle is not None else load_dataset(dataset, source)
    documents = bundle.eval_documents[: lm_config.max_documents] if lm_config.max_documents else bundle.eval_documents
    if not documents:
        raise ValueError(f"No evaluation documents for {dataset}; check eval.jsonl in {source}")
    corpus_fingerprint = corpus_fingerprint or _corpus_fingerprint(bundle.documents)
    eval_fingerprint = _corpus_fingerprint(documents)
    tokenizer = tokenizer_factory()
    plans = plan_documents(documents, tokenizer, lm_config)
    collection = collection_name(dataset, "en")
    store_root = _technique_root(index_root, technique, dataset)
    resume = output / "_resume"
    retrieval_key = {
        "dataset": dataset, "collection": collection,
        "store": os.getenv("QDRANT_URL", "").strip() or str(Path(store_root).resolve()),
        "pipeline_fingerprint": pipeline_config.fingerprint(), "corpus_fingerprint": corpus_fingerprint,
        "eval_fingerprint": eval_fingerprint, "model_fingerprint": model_fingerprint,
        "chunk_tokens": lm_config.chunk_tokens, "max_tokens_per_doc": lm_config.max_tokens_per_doc,
        "context_tokens": lm_config.context_tokens,
    }
    contexts = {}
    if "retrieval" in lm_config.modes:
        cache_path = resume / "contexts.jsonl"
        _prepare_resume_file(cache_path, retrieval_key)
        contexts = _retrieve_contexts(plans, collection, store_root, pipeline_config, tokenizer,
                                      lm_config.context_tokens, cache_path)
    scores_path = resume / "scores.jsonl"
    _prepare_resume_file(scores_path, retrieval_key)
    scored = {(row["id"], row["mode"]): row for row in _load_resumable(scores_path)}
    todo = {mode: [plan for plan in plans if (plan.id, mode) not in scored] for mode in lm_config.modes}
    LOGGER.info("DiLLeMa LM scoring: %s", {mode: f"{len(plans) - len(items)}/{len(plans)} done"
                                           for mode, items in todo.items()})
    latency = None
    latency_path = resume / "latency.json"
    runs = lm_config.latency.runs or latency_runs
    if lm_config.latency.enabled:
        latency_key = {**retrieval_key, "latency": lm_config.latency.public_dict(), "runs": runs}
        _prepare_resume_file(latency_path, latency_key)
        if latency_path.is_file():
            latency = json.loads(latency_path.read_text(encoding="utf-8"))
            LOGGER.info("DiLLeMa latency: reusing %s", latency_path)
    if any(todo.values()) or (lm_config.latency.enabled and latency is None):
        runtime = runtime_factory()
        if not hasattr(runtime, "model") or not hasattr(runtime, "tokenizer"):
            raise ValueError("DiLLeMa perplexity needs a local Hugging Face generator (generator.active: qwen)")
        try:
            with scores_path.open("a", encoding="utf-8", newline="\n") as sink:
                for mode, items in todo.items():
                    for row in score_plans(items, contexts, runtime.model, runtime.tokenizer, lm_config, mode,
                                           sink=sink):
                        scored[(row["id"], mode)] = row
            if lm_config.latency.enabled and latency is None:
                latency = run_latency(collection, store_root, pipeline_config, runtime, lm_config.latency, runs,
                                      lm_config.context_tokens, CONTEXT_SEPARATOR)
                write_json(latency_path, latency)
        finally:
            del runtime
            release_cuda_memory("DiLLeMa LM scoring phase")
    rows = [scored[(plan.id, mode)] for mode in lm_config.modes for plan in plans]
    retrieval_ms = [value["latency_ms"] for value in contexts.values()]
    metrics = {
        "dataset": dataset, "task": "lm", "technique": technique,
        "modes": {mode: _summary([row for row in rows if row["mode"] == mode]) for mode in lm_config.modes},
        "retrieval_latency_ms_mean": sum(retrieval_ms) / len(retrieval_ms) if retrieval_ms else None,
        "latency": latency["summary"] if latency else None,
        "comparability": "bits_per_byte is tokenizer-independent; perplexity is per generator token; "
                         "latency follows the RETRO/PipeRAG end-to-end protocol (latency.json)",
    }
    output.mkdir(parents=True, exist_ok=True)
    if latency:
        write_json(output / "latency.json", latency)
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
        "corpus_fingerprint": corpus_fingerprint,
        "eval_fingerprint": eval_fingerprint, "model_fingerprint": model_fingerprint,
        "python": platform.python_version(),
        "files": ["manifest.json", "predictions.jsonl", "metrics.json", "config.json"]
                 + (["latency.json"] if latency else []),
    })
    return metrics
