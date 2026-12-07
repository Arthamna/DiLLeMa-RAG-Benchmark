"""Chunk embeddings for a PipeRAG index: naive (upstream) or late chunking.

The output always has one row per row of ``chunks.npy``, in the same order,
L2-normalized and stored as ``float16`` like upstream ``embed_chunks.py``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from .alignment import assign_tokens, t5_chunk_spans
from .pooling import embed_with_overlap, macro_windows, pool_groups

LOGGER = logging.getLogger(__name__)
STRATEGIES = ("naive", "late")


@dataclass
class EmbeddingStats:
    strategy: str
    documents: int = 0
    chunks: int = 0
    long_documents: int = 0           # needed more than one macro window
    forward_windows: int = 0
    fallback_chunks: int = 0          # late chunking: no encoder token → naive embedding
    unassigned_tokens: int = 0
    max_document_tokens: int = 0
    notes: list[str] = field(default_factory=list)

    def public_dict(self) -> dict:
        return asdict(self)


def decode_chunks(t5_tokenizer, chunks: np.ndarray) -> list[str]:
    return [t5_tokenizer.decode(chunks[i, :], skip_special_tokens=True) for i in range(chunks.shape[0])]


def embed_naive(encoder, t5_tokenizer, chunks: np.ndarray) -> tuple[np.ndarray, EmbeddingStats]:
    """Upstream ``embed_chunks.py``: decode each 64-token chunk and embed it on its own."""

    stats = EmbeddingStats("naive", chunks=int(chunks.shape[0]))
    embeddings = encoder.encode_passages(decode_chunks(t5_tokenizer, chunks))
    return embeddings.astype(np.float16), stats


def embed_late(
    encoder, t5_tokenizer, texts: Sequence[str], chunks: np.ndarray, seq2chunk: np.ndarray,
    macro_size: int, overlap: int, chunk_size: int = 64,
) -> tuple[np.ndarray, EmbeddingStats]:
    """Late chunking over RETRO chunks (Algorithms 1 and 2 of the paper)."""

    import torch

    if macro_size <= 0 or macro_size > encoder.spec.max_length:
        raise ValueError(f"macro_size must be in [1, {encoder.spec.max_length}] for {encoder.spec.key}")
    stats = EmbeddingStats("late", documents=len(texts), chunks=int(chunks.shape[0]))
    out = np.zeros((chunks.shape[0], encoder.dim), dtype=np.float32)
    fallback: list[int] = []
    bounds = list(seq2chunk) + [chunks.shape[0]]
    prefix = encoder.spec.passage_prefix
    tokenizer = encoder.tokenizer
    for doc, text in enumerate(texts):
        first, last = int(bounds[doc]), int(bounds[doc + 1])
        t5 = t5_chunk_spans(t5_tokenizer, text, chunk_size)
        expected = chunks[first:last].astype(np.int64)
        if t5.token_ids.shape != expected.shape or not np.array_equal(t5.token_ids, expected):
            raise ValueError(f"T5 re-tokenization of document {doc} does not match chunks.npy")
        encoded = tokenizer(prefix + text, add_special_tokens=True, return_offsets_mapping=True,
                            truncation=False, return_tensors="pt")
        offsets = [tuple(int(v) for v in pair) for pair in encoded["offset_mapping"][0].tolist()]
        input_ids, attention_mask = encoded["input_ids"], encoded["attention_mask"]
        n_tokens = int(input_ids.shape[1])
        windows = macro_windows(n_tokens, macro_size, overlap)
        stats.forward_windows += len(windows)
        stats.long_documents += int(len(windows) > 1)
        stats.max_document_tokens = max(stats.max_document_tokens, n_tokens)
        hidden = embed_with_overlap(
            lambda ids, mask: encoder.token_embeddings(ids, mask), input_ids, attention_mask, macro_size, overlap,
        )[0]
        assert hidden.shape[0] == n_tokens, (hidden.shape, n_tokens)
        groups, unassigned = assign_tokens(offsets, t5.char_spans, text_start=len(prefix))
        stats.unassigned_tokens += unassigned
        for j, vector in enumerate(pool_groups(hidden, groups)):
            if vector is None:
                fallback.append(first + j)
            else:
                out[first + j] = vector
        del hidden
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if fallback:
        out[fallback] = encoder.encode_passages(decode_chunks(t5_tokenizer, chunks[fallback]))
    stats.fallback_chunks = len(fallback)
    return out.astype(np.float16), stats


def embed_chunks(
    strategy: str, encoder, t5_tokenizer, texts: Sequence[str], chunks: np.ndarray, seq2chunk: np.ndarray,
    macro_size: int, overlap: int,
) -> tuple[np.ndarray, EmbeddingStats]:
    if strategy == "naive":
        return embed_naive(encoder, t5_tokenizer, chunks)
    if strategy == "late":
        return embed_late(encoder, t5_tokenizer, texts, chunks, seq2chunk, macro_size, overlap)
    raise ValueError(f"Unknown chunk embedding strategy {strategy!r}; choose one of {STRATEGIES}")
