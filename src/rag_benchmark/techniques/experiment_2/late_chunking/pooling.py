"""Late chunking pooling, following ``jina-ai/late-chunking`` @ 1d3bb02.

``embed_with_overlap``, ``chunked_pooling`` and ``extend_special_tokens`` behave like
``AbsTaskChunkedRetrieval._embed_with_overlap``, ``chunked_pooling.chunked_pooling``
and ``AbsTaskChunkedRetrieval._extend_special_tokens`` in that repository
(Apache-2.0). ``tests/test_pooling.py`` checks them against copies of the originals.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

ForwardFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def macro_windows(n_tokens: int, macro_size: int, overlap: int) -> list[tuple[int, int]]:
    """Token windows of long late chunking (Algorithm 2).

    ``macro_size <= 0`` disables long late chunking (one window over the whole text),
    which is also the repository default.
    """

    if macro_size <= 0 or n_tokens <= macro_size:
        return [(0, n_tokens)]
    if overlap < 0 or overlap >= macro_size:
        raise ValueError(f"overlap must be in [0, macro_size): overlap={overlap}, macro_size={macro_size}")
    return [(start, min(start + macro_size, n_tokens)) for start in range(0, n_tokens, macro_size - overlap)]


def embed_with_overlap(
    forward: ForwardFn, input_ids: torch.Tensor, attention_mask: torch.Tensor, macro_size: int, overlap: int,
) -> torch.Tensor:
    """Token embeddings of a whole text, computed window by window.

    Windows are raw slices of the full tokenization: only the first window holds
    ``[CLS]`` and only the last one holds ``[SEP]``. Every window after the first
    drops its first ``overlap`` outputs, which the previous window already covered.
    Returns ``[1, n_tokens, dim]``.
    """

    outputs = []
    for start, end in macro_windows(input_ids.shape[1], macro_size, overlap):
        hidden = forward(input_ids[:, start:end], attention_mask[:, start:end])
        outputs.append(hidden[:, overlap:] if start > 0 else hidden)
    return torch.cat(outputs, dim=1)


def chunked_pooling(token_embeddings: torch.Tensor, spans: Sequence[tuple[int, int]], max_length=None) -> list[np.ndarray]:
    """Mean of ``token_embeddings[start:end]`` for each span; empty spans are dropped (repository behaviour)."""

    if max_length is not None:
        spans = [(start, min(end, max_length - 1)) for (start, end) in spans if start < (max_length - 1)]
    return [
        (token_embeddings[start:end].sum(dim=0) / (end - start)).float().detach().cpu().numpy()
        for start, end in spans
        if (end - start) >= 1
    ]


def extend_special_tokens(
    annotations: Sequence[tuple[int, int]], n_instruction_tokens: int = 0, include_prefix: bool = True,
    include_sep: bool = True,
) -> list[tuple[int, int]]:
    """Shift spans computed without special tokens; the first span absorbs ``[CLS]`` and the
    instruction tokens, the last span absorbs ``[SEP]``."""

    new_annotations = []
    for i in range(len(annotations)):
        add_left_offset = 1 if (not include_prefix) or int(i > 0) else 0
        left_offset = 1 + n_instruction_tokens
        left = annotations[i][0] + add_left_offset * left_offset
        add_sep = 1 if include_sep and ((i + 1) == len(annotations)) else 0
        right_offset = left_offset + add_sep
        right = annotations[i][1] + right_offset
        new_annotations.append((left, right))
    return new_annotations


def pool_groups(token_embeddings: torch.Tensor, groups: Sequence[Sequence[int]]) -> list[np.ndarray | None]:
    """Mean-pool and L2-normalize each group of token positions; ``None`` for an empty group.

    Unlike ``chunked_pooling`` this keeps one entry per chunk, because PipeRAG needs
    exactly one embedding per row of ``chunks.npy``. Normalization matches upstream
    ``normalize_embeddings=True``, which the L2 FAISS index assumes.
    """

    result: list[np.ndarray | None] = []
    for positions in groups:
        if not positions:
            result.append(None)
            continue
        index = torch.as_tensor(list(positions), dtype=torch.long, device=token_embeddings.device)
        pooled = token_embeddings.index_select(0, index).float().mean(dim=0)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=0)
        result.append(pooled.cpu().numpy())
    return result
