"""Map RETRO's 64-token T5 chunks onto the token positions of an embedding model.

RETRO chunk boundaries live in T5 token space (fixed by the checkpoint), while
the embedding model has its own tokenizer. Like Algorithm 1 of the paper, the
two are joined through character offsets:

1. T5 chunk ``j`` covers the characters ``[min start, max end)`` of its non-special tokens.
2. An encoder token belongs to the chunk that contains the midpoint of its characters.
3. Tokens without characters before the first text token (``[CLS]``) and the
   instruction prefix go to the first chunk; tokens without characters after the
   last text token (``[SEP]``) go to the last chunk that has text.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

CharSpan = tuple[int, int]


@dataclass(frozen=True, slots=True)
class T5Chunks:
    token_ids: np.ndarray            # [n_chunks, chunk_size], padded like chunks.npy
    char_spans: list[CharSpan | None]


def t5_chunk_spans(t5_tokenizer, text: str, chunk_size: int = 64) -> T5Chunks:
    encoded = t5_tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [tuple(item) for item in encoded["offset_mapping"]]
    n_chunks = max(1, -(-len(ids) // chunk_size))
    padded = np.full(n_chunks * chunk_size, t5_tokenizer.pad_token_id, dtype=np.int64)
    padded[:len(ids)] = ids
    special = set(t5_tokenizer.all_special_ids)
    spans: list[CharSpan | None] = []
    for j in range(n_chunks):
        block = [
            offsets[i] for i in range(j * chunk_size, min((j + 1) * chunk_size, len(ids)))
            if ids[i] not in special and offsets[i][1] > offsets[i][0]
        ]
        spans.append((min(s for s, _ in block), max(e for _, e in block)) if block else None)
    return T5Chunks(padded.reshape(n_chunks, chunk_size), spans)


def assign_tokens(
    offsets: list[CharSpan], spans: list[CharSpan | None], text_start: int = 0,
) -> tuple[list[list[int]], int]:
    """Group encoder token positions by T5 chunk.

    ``offsets`` are the encoder's character offsets over ``prefix + text``;
    ``text_start = len(prefix)``. ``spans`` are T5 chunk spans over ``text``.
    Returns the groups and the number of encoder tokens that had characters but no chunk.
    """

    groups: list[list[int]] = [[] for _ in spans]
    live = [j for j, span in enumerate(spans) if span is not None]
    if not live:
        return groups, 0
    starts = [spans[j][0] for j in live]
    text_tokens = [i for i, (s, e) in enumerate(offsets) if e > s and s >= text_start]
    first_text = text_tokens[0] if text_tokens else len(offsets)
    last_text = text_tokens[-1] if text_tokens else -1
    unassigned = 0
    for i, (s, e) in enumerate(offsets):
        if e > s and s >= text_start:
            mid = (s + e) / 2 - text_start
            k = bisect.bisect_right(starts, mid) - 1
            groups[live[max(k, 0)]].append(i)
        elif e > s:                      # instruction prefix characters
            groups[live[0]].append(i)
        elif i < first_text:             # [CLS] and other leading special tokens
            groups[live[0]].append(i)
        elif i > last_text:              # [SEP] and other trailing special tokens
            groups[live[-1]].append(i)
        else:
            unassigned += 1
    return groups, unassigned
