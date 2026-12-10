"""Port of vendored ``src/data/tokenize_and_chunk.py`` as functions (PORT.md C6).

The tokenization is the same: T5 (``t5-base``) fast tokenizer, special tokens on,
each document padded to a multiple of ``chunk_size`` and reshaped into chunks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np

TOKENIZER_NAME = "t5-base"


def get_tokenizer():
    from transformers import AutoTokenizer

    # Set model_max_length to suppress warning
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True, model_max_length=10000)


def tokenize_document(tokenizer, text: str, chunk_size: int = 64) -> np.ndarray:
    tokens = tokenizer.encode(
        text,
        return_tensors="np",
        add_special_tokens=True,
        padding=True,
        pad_to_multiple_of=chunk_size)[0]
    return tokens.reshape(-1, chunk_size)


def tokenize_and_chunk(texts: Iterable[str], out_dir: Path, chunk_size: int = 64, tokenizer=None) -> dict[str, int]:
    """Write ``chunks.npy``, ``seq2chunk.npy`` and ``chunk2seq.npy`` exactly as upstream does."""

    tokenizer = tokenizer or get_tokenizer()
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    seq2chunk_index: list[int] = []
    chunk2seq_index: list[int] = []
    blocks: list[np.ndarray] = []
    total = 0
    for n_seq, text in enumerate(texts):
        tokens = tokenize_document(tokenizer, text, chunk_size)
        blocks.append(tokens.astype(np.uint16))
        seq2chunk_index.append(total)
        chunk2seq_index += [n_seq] * tokens.shape[0]
        total += tokens.shape[0]
    chunks = np.concatenate(blocks, axis=0) if blocks else np.empty((0, chunk_size), dtype=np.uint16)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "chunks.npy", chunks)
    np.save(out_dir / "seq2chunk.npy", np.array(seq2chunk_index, dtype=np.int64))
    np.save(out_dir / "chunk2seq.npy", np.array(chunk2seq_index, dtype=np.int32))
    return {"sequences": len(seq2chunk_index), "chunks": int(total)}


def read_docs_jsonl(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
