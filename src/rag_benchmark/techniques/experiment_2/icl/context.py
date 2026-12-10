"""Turn RETRO neighbour chunk ids into prompt evidence (PLAN.md §2.2).

A RETRO neighbour is the matched 64-token T5 chunk plus ``continuation_chunks``
following chunks of the same document. Decoding those T5 ids back to text can
produce ``<unk>``, so the text is cut from the original document through the
character offsets of the T5 tokenization (``late_chunking.alignment``), which is
the same tokenization ``piperag_modern.chunking.tokenize_document`` indexed.
Decoding is the fallback when a document's offsets do not reproduce its index
chunk count.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..late_chunking.alignment import t5_chunk_spans

CONTEXT_SOURCES = ("offsets", "decode")


@dataclass(slots=True)
class Neighbour:
    chunk_id: int
    rank: int
    document: int
    start: int
    end: int
    text: str
    source: str


@dataclass(slots=True)
class PackedEvidence:
    text: str
    neighbours: list[Neighbour]
    blocks: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ContextPacker:
    def __init__(self, documents: Sequence[Any], seq2chunk: np.ndarray, chunk2seq: np.ndarray, tokenizer: Any,
                 continuation_chunks: int = 1, chunk_size: int = 64, source: str = "offsets"):
        if source not in CONTEXT_SOURCES:
            raise ValueError(f"context_source must be one of {CONTEXT_SOURCES}")
        if len(seq2chunk) != len(documents):
            raise ValueError(f"seq2chunk has {len(seq2chunk)} entries for {len(documents)} documents")
        self.documents = documents
        self.seq2chunk = np.asarray(seq2chunk, dtype=np.int64)
        self.chunk2seq = np.asarray(chunk2seq, dtype=np.int64)
        self.tokenizer = tokenizer
        self.continuation_chunks = int(continuation_chunks)
        self.chunk_size = int(chunk_size)
        self.source = source
        self._spans: dict[int, Any] = {}

    # ------------------------------------------------------------------ chunk -> text

    def _document_chunks(self, seq: int) -> int:
        end = int(self.seq2chunk[seq + 1]) if seq + 1 < len(self.seq2chunk) else len(self.chunk2seq)
        return end - int(self.seq2chunk[seq])

    def _t5(self, seq: int):
        if seq not in self._spans:
            self._spans[seq] = t5_chunk_spans(self.tokenizer, self.documents[seq].text, self.chunk_size)
        return self._spans[seq]

    def neighbour(self, chunk_id: int, rank: int) -> Neighbour:
        seq = int(self.chunk2seq[chunk_id])
        first = int(chunk_id) - int(self.seq2chunk[seq])
        count = self._document_chunks(seq)
        last = min(first + self.continuation_chunks, count - 1)
        chunks = self._t5(seq)
        text_of = self.documents[seq].text
        aligned = len(chunks.char_spans) == count
        if self.source == "offsets" and aligned:
            spans = [span for span in chunks.char_spans[first:last + 1] if span is not None]
            if spans:
                start, end = spans[0][0], spans[-1][1]
                text = text_of[start:end].strip()
                if text:
                    return Neighbour(int(chunk_id), rank, seq, start, end, text, "offsets")
        ids = chunks.token_ids[first:last + 1].reshape(-1) if aligned else np.empty(0, dtype=np.int64)
        text = self.tokenizer.decode([int(i) for i in ids], skip_special_tokens=True).strip()
        return Neighbour(int(chunk_id), rank, seq, -1, -1, text, "decode" if aligned else "decode_misaligned")

    # ------------------------------------------------------------------ packing

    def label(self, seq: int) -> str:
        document = self.documents[seq]
        return str(getattr(document, "title", "") or getattr(document, "source_path", "") or document.id)

    def pack(self, chunk_ids: Sequence[int]) -> PackedEvidence:
        """Format like ``dillema.augmentation.pack_parent_pages``; overlapping same-document neighbours merge."""

        started = time.perf_counter()
        neighbours = [self.neighbour(int(cid), rank) for rank, cid in enumerate(chunk_ids, 1)
                      if 0 <= int(cid) < len(self.chunk2seq)]
        blocks: list[dict[str, Any]] = []
        for item in neighbours:
            if not item.text:
                continue
            merged = False
            for block in blocks:
                if block["document"] != item.document:
                    continue
                if item.start >= 0 and block["start"] >= 0 and item.start <= block["end"] and item.end >= block["start"]:
                    block["start"], block["end"] = min(block["start"], item.start), max(block["end"], item.end)
                    block["text"] = self.documents[item.document].text[block["start"]:block["end"]].strip()
                    merged = True
                    break
                if item.text == block["text"] or item.text in block["text"]:
                    merged = True
                    break
            if not merged:
                blocks.append({"document": item.document, "start": item.start, "end": item.end, "text": item.text})
        text = "\n\n---\n\n".join(f"Source: {self.label(b['document'])}\n{b['text']}" for b in blocks)
        sources: dict[str, int] = {}
        for item in neighbours:
            sources[item.source] = sources.get(item.source, 0) + 1
        return PackedEvidence(text, neighbours, len(blocks), {
            "context_latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "context_blocks": len(blocks),
            "context_chars": len(text),
            "context_sources": sources,
            "context_unk": text.count("<unk>"),
        })
