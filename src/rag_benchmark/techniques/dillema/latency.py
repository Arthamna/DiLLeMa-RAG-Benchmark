"""End-to-end generation latency for DiLLeMa with the RETRO/PipeRAG protocol.

The protocol copies ``inference/evaluate_rag_performance.py`` (upstream PipeRAG):

* batch size 1, prompt ``"Start to"``;
* the model generates until the sequence holds ``seq_len`` tokens, prompt included;
* each time the sequence length reaches a multiple of ``retrieval_interval``, the last
  ``retrieval_interval`` tokens become the retrieval query, and the next tokens are
  generated with the new context;
* the first chunk has no retrieved context, as in upstream;
* each run is timed from the first generated token to the last one, and the
  per-token time of a retrieval step includes that retrieval.

DiLLeMa puts the retrieved context in front of the sequence, so every retrieval
step starts a new ``generate`` call over ``context + separator + sequence``. The KV
cache is kept inside a chunk only. This cost is part of the DiLLeMa design and is
measured. Retrieval and generation run one after the other (no stale retrieval),
so the DiLLeMa numbers correspond to RETRO with ``staleness: false``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)
UPSTREAM_PROMPT = "Start to"


@dataclass(frozen=True, slots=True)
class LatencyConfig:
    enabled: bool = True
    seq_len: int = 1024
    retrieval_interval: int = 64
    # None uses paper_evaluation.latency_runs, the same number of runs as RETRO/PipeRAG.
    runs: int | None = None
    warmup_runs: int = 1
    prompt: str = UPSTREAM_PROMPT

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "LatencyConfig":
        value = value or {}
        config = cls(
            enabled=bool(value.get("enabled", True)),
            seq_len=int(value.get("seq_len", 1024)),
            retrieval_interval=int(value.get("retrieval_interval", 64)),
            runs=int(value["runs"]) if value.get("runs") else None,
            warmup_runs=int(value.get("warmup_runs", 1)),
            prompt=str(value.get("prompt", UPSTREAM_PROMPT)),
        )
        if config.retrieval_interval <= 0 or config.seq_len <= config.retrieval_interval or config.warmup_runs < 0:
            raise ValueError("lm_evaluation.latency needs retrieval_interval > 0, seq_len > retrieval_interval, "
                             "warmup_runs >= 0")
        return config

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync(model) -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


def _generate(model, tokenizer, input_ids: list[int], count: int) -> list[int]:
    """Greedy generation of exactly ``count`` new tokens."""

    import torch

    device = next(model.parameters()).device
    tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.inference_mode():
        output = model.generate(
            input_ids=tensor, attention_mask=torch.ones_like(tensor), do_sample=False, num_beams=1,
            max_new_tokens=count, min_new_tokens=count, use_cache=True, pad_token_id=pad,
        )
    return output[0, len(input_ids):].tolist()


def generate_sequence(retrieve: Callable[[str], list[int]], generate: Callable[[list[int], int], list[int]],
                      decode: Callable[[list[int]], str], prompt_ids: list[int], separator_ids: list[int],
                      config: LatencyConfig, sync: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """One timed sequence. ``retrieve`` maps a query text to context token ids."""

    if not prompt_ids:
        raise ValueError("The latency prompt must have at least one token")
    sequence = list(prompt_ids)
    context_ids: list[int] = []
    per_token_ms: list[float] = []
    retrieval_ms: list[float] = []
    generation_ms: list[float] = []
    while len(sequence) < config.seq_len:
        step_retrieval = 0.0
        if len(sequence) % config.retrieval_interval == 0:
            started = time.perf_counter()
            context_ids = list(retrieve(decode(sequence[-config.retrieval_interval:])))
            step_retrieval = (time.perf_counter() - started) * 1000
            retrieval_ms.append(step_retrieval)
        boundary = (len(sequence) // config.retrieval_interval + 1) * config.retrieval_interval
        count = min(boundary, config.seq_len) - len(sequence)
        head = context_ids + separator_ids if context_ids else []
        sync()
        started = time.perf_counter()
        new_ids = generate(head + sequence, count)[:count]
        sync()
        elapsed = (time.perf_counter() - started) * 1000
        if not new_ids:
            raise RuntimeError("The generator returned no tokens")
        generation_ms.append(elapsed)
        sequence += new_ids
        token_ms = [elapsed / len(new_ids)] * len(new_ids)
        token_ms[0] += step_retrieval
        per_token_ms += token_ms
    return {
        "sequence_latency_total_ms": sum(per_token_ms),
        "sequence_latency_per_token_ms": per_token_ms,
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "generated_tokens": len(per_token_ms),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_runs(runs: list[dict[str, Any]], config: LatencyConfig) -> dict[str, Any]:
    totals = [run["sequence_latency_total_ms"] for run in runs]
    tokens = [value for run in runs for value in run["sequence_latency_per_token_ms"]]
    retrievals = [value for run in runs for value in run["retrieval_ms"]]
    generation = sum(sum(run["generation_ms"]) for run in runs)
    generated = sum(run["generated_tokens"] for run in runs)
    return {
        "protocol": "upstream PipeRAG evaluate_rag_performance.py: batch 1, prompt, generate to seq_len "
                    "tokens, retrieval every retrieval_interval tokens on the last interval tokens",
        **config.public_dict(),
        "runs": len(runs),
        "staleness": False,
        "latency_ms": _mean(totals),
        "latency_per_token_ms": _mean(tokens),
        "retrieval_ms_mean": _mean(retrievals),
        "retrievals_per_sequence": len(retrievals) / len(runs) if runs else None,
        "generation_ms_per_token_mean": generation / generated if generated else None,
        "sequence_latency_total_ms": totals,
        "tokenizer": "generator",
    }


def run_latency(collection: str, store_root, pipeline_config, runtime, config: LatencyConfig,
                runs: int, context_tokens: int, separator: str) -> dict[str, Any]:
    """Load the DiLLeMa retriever next to ``runtime`` and time ``runs`` sequences after warm-up."""

    from ...shared.device import release_cuda_memory, resolve_torch_device
    from .embedding import E5Embedding
    from .pipeline import RAGPipeline
    from .rerank import CrossEncoderReranker
    from .store import QdrantStore

    tokenizer, model = runtime.tokenizer, runtime.model
    device = resolve_torch_device("DiLLeMa latency retrieval")
    store = QdrantStore(store_root)
    embedder = reranker = pipeline = None
    try:
        if not store.client.collection_exists(collection):
            raise FileNotFoundError(f"Qdrant collection {collection!r} not found; run the index stage first")
        embedder = E5Embedding(pipeline_config.embedding_model, device=device)
        reranker = CrossEncoderReranker(pipeline_config.reranker_model, device=device)
        pipeline = RAGPipeline(store, embedder, reranker, pipeline_config)

        def retrieve(query: str) -> list[int]:
            packed = pipeline.retrieve(collection, query)
            if not packed.text:
                return []
            return list(tokenizer(packed.text, add_special_tokens=False)["input_ids"])[:context_tokens]

        bos = getattr(tokenizer, "bos_token_id", None)
        prompt_ids = ([bos] if bos is not None else []) + list(
            tokenizer(config.prompt, add_special_tokens=False)["input_ids"])
        separator_ids = list(tokenizer(separator, add_special_tokens=False)["input_ids"])
        results = []
        for number in range(config.warmup_runs + runs):
            result = generate_sequence(
                retrieve, lambda ids, count: _generate(model, tokenizer, ids, count),
                lambda ids: tokenizer.decode(ids), prompt_ids, separator_ids, config, lambda: _sync(model),
            )
            warmup = number < config.warmup_runs
            LOGGER.info("DiLLeMa latency %s %d: %.1f ms for %d tokens", "warm-up" if warmup else "run",
                        number + 1, result["sequence_latency_total_ms"], result["generated_tokens"])
            if not warmup:
                results.append(result)
    finally:
        store.close()
        del pipeline, reranker, embedder
        release_cuda_memory("DiLLeMa latency phase")
    return {"summary": summarize_runs(results, config), "runs": results}
