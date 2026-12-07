"""Port of vendored ``src/evaluate_retro_realtime_retrieval.py`` (PORT.md C2, C3, C7).

The realtime-retrieval dataset is built as in upstream
``train_retro.get_realtime_retrieval_retro_dataset_from_spec`` (query windows of
64 tokens every ``retrieval_interval`` tokens, embedded with the injected encoder).
``trainer.test`` is replaced by a plain loop with the same metric as
``RetroModelLMHeadLightning.test_step``: the mean token loss over all labels that
are not ``-100`` (torchmetrics ``MeanMetric``), and ``perplexity = exp(mean)``.

Modes follow upstream ``evaluation_perplexity_all.py``. ``stale_dynamic_nprobe``
needs upstream's GPU performance model and is not ported.
"""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .checkpoint import load_config, load_retro
from .chunking import get_tokenizer
from .dataset_retro import (
    ChunkedSequenceDataset, RetroDatasetRetrieveRealTime, RetroDatasetRetrieveRealTimeRetrieveOnce,
    RetroDatasetRetrieveRealTimeStale, RetroTrainingExample, ShardedChunkedSequenceDataset,
)

MODES = {
    "original": {"staleness": 0, "remove_stale_context": 0, "no_retrieval": 0, "one_retrieval": 0},
    "stale": {"staleness": 1, "remove_stale_context": 1, "no_retrieval": 0, "one_retrieval": 0},
    "no_retrieval": {"staleness": 0, "remove_stale_context": 0, "no_retrieval": 1, "one_retrieval": 0},
    "one_retrieval": {"staleness": 0, "remove_stale_context": 0, "no_retrieval": 0, "one_retrieval": 1},
}


def realtime_dataset(
    spec_file: Path, encoder, num_neighbours=2, continuation_chunks=1, pad_token_idx=0, max_len=1024,
    staleness=False, remove_stale_context=False, no_retrieval=False, one_retrieval=False,
    retrieval_interval=64, nprobe=None, tokenizer=None,
):
    import faiss

    spec = json.load(Path(spec_file).open())
    base_dir = Path(spec_file).parent
    stale_steps = retrieval_interval if staleness else None
    index = faiss.read_index(str(base_dir / spec["neighbours"]["faiss_index"]))
    assert index.is_trained, "The index must be trained"
    if nprobe is not None:
        index.nprobe = nprobe
    elif "nprobe" in spec["neighbours"]:
        index.nprobe = int(spec["neighbours"]["nprobe"])

    input_dataset = ShardedChunkedSequenceDataset([
        ChunkedSequenceDataset(
            chunks=base_dir / shard["chunks"],
            seq2chunk=base_dir / shard["seq2chunk"],
            chunk2seq=base_dir / shard["chunk2seq"]
        )
        for shard in spec["shards"]
    ])
    chunk_size = input_dataset.chunk_size
    chunk_tokenizer = tokenizer or get_tokenizer()
    query_chunk_embeddings = []
    for seq_index in range(input_dataset.num_sequences):
        input_chunk_indices = input_dataset.get_chunk_indices_of_sequence(seq_index)
        input_ids = np.concatenate([input_dataset.get_chunk_tokens(i) for i in input_chunk_indices], axis=0)
        num_query_chunks = int(np.ceil((input_ids.shape[0] - chunk_size) / retrieval_interval)) + 1
        query_window_tokens = [
            chunk_tokenizer.decode(input_ids[i * retrieval_interval: i * retrieval_interval + chunk_size], skip_special_tokens=True)
            for i in range(num_query_chunks)
        ]
        query_chunk_embeddings.append(encoder.encode_queries(query_window_tokens))

    index_spec = json.load((base_dir / spec["neighbours"]["index_spec"]).open())
    index_base_dir = base_dir / Path(spec["neighbours"]["index_spec"]).parent
    retrieval_dataset = ShardedChunkedSequenceDataset([
        ChunkedSequenceDataset(
            chunks=index_base_dir / shard["chunks"],
            seq2chunk=index_base_dir / shard["seq2chunk"],
            chunk2seq=index_base_dir / shard["chunk2seq"]
        )
        for shard in index_spec
    ])
    common = dict(
        input_dataset=input_dataset, retrieval_dataset=retrieval_dataset, index=index,
        query_chunk_embeddings=query_chunk_embeddings, num_neighbours=num_neighbours,
        continuation_chunks=continuation_chunks, pad_token_idx=pad_token_idx, max_len=max_len,
        no_retrieval=no_retrieval, retrieval_interval=retrieval_interval,
    )
    if one_retrieval:
        return RetroDatasetRetrieveRealTimeRetrieveOnce(**common)
    if not staleness:
        return RetroDatasetRetrieveRealTime(**common)
    assert stale_steps == retrieval_interval
    return RetroDatasetRetrieveRealTimeStale(remove_stale_context=remove_stale_context, **common)


def retro_collate_fn(batch: List[RetroTrainingExample], pad_token_idx: int):
    max_input_len = max(ex.input_ids.shape[0] for ex in batch)
    max_input_chunks = max(ex.neighbour_ids.shape[0] for ex in batch)
    max_neighbour_len = max(ex.neighbour_ids.shape[-1] for ex in batch)

    input_ids = torch.stack([
        F.pad(ex.input_ids, (0, max_input_len - ex.input_ids.shape[0]), value=pad_token_idx)
        for ex in batch
    ])
    neighbour_ids = torch.stack([
        F.pad(ex.neighbour_ids, (0, max_neighbour_len - ex.neighbour_ids.shape[-1],
                                 0, 0,
                                 0, max_input_chunks - ex.neighbour_ids.shape[0]), value=pad_token_idx)
        for ex in batch
    ])
    labels = torch.stack([
        F.pad(ex.labels, (0, max_input_len - ex.labels.shape[0]), value=-100)
        for ex in batch
    ])
    return input_ids, neighbour_ids, labels


@torch.no_grad()
def evaluate_perplexity(
    spec_file: Path, retro_config: Path, checkpoint: Path, encoder, mode: str = "original",
    num_neighbours: int = 2, continuation_chunks: int = 1, max_len: int = 1024, retrieval_interval: int = 64,
    nprobe: int | None = None, batch_size: int = 8, device: str | None = None,
) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unsupported perplexity mode {mode!r}; ported modes: {sorted(MODES)}")
    flags = MODES[mode]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config(retro_config)
    dataset = realtime_dataset(
        spec_file, encoder, num_neighbours=num_neighbours, continuation_chunks=continuation_chunks,
        pad_token_idx=config.pad_token_idx, max_len=max_len, staleness=bool(flags["staleness"]),
        remove_stale_context=bool(flags["remove_stale_context"]), no_retrieval=bool(flags["no_retrieval"]),
        one_retrieval=bool(flags["one_retrieval"]), retrieval_interval=retrieval_interval, nprobe=nprobe,
    )
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=partial(retro_collate_fn, pad_token_idx=config.pad_token_idx))
    model = load_retro(checkpoint, config, device=device, strict=False).to(device)
    model.set_retrieval_interval(retrieval_interval)
    total = 0.0
    count = 0
    for input_ids, neighbour_ids, labels in loader:
        input_ids, neighbour_ids, labels = input_ids.to(device), neighbour_ids.to(device), labels.to(device)
        output = model(input_ids, neighbour_ids, retrieval_interval=retrieval_interval, labels=labels, loss_reduction="none")
        losses = output.loss[labels != -100].double()
        total += float(losses.sum())
        count += int(losses.numel())
    mean = total / count if count else float("nan")
    return {"mode": mode, "loss": mean, "perplexity": math.exp(mean) if count else float("nan"),
            "tokens": count, "sequences": len(dataset), "nprobe": nprobe, "max_len": max_len,
            "retrieval_interval": retrieval_interval}
