"""Port of vendored ``qa/generate_answer_using_faiss.py`` (with patches P1 and P8).

Prompt construction, neighbour export and decoding follow upstream line by line;
only ``model.generate`` is replaced by :func:`generation.greedy_generate`
(PORT.md C1) and the encoder is injected (C3). Rows have the same keys as the
upstream ``answers.jsonl``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from .checkpoint import load_config, load_retro
from .chunking import get_tokenizer
from .faiss_retrieval import FaissRetriever
from .generation import greedy_generate
from .retrieval import DummyRetriever

PROMPT_PREFIX = "Question: "
PROMPT_SUFFIX = "\n Answer: "


@dataclass(frozen=True, slots=True)
class QASettings:
    retro_config: Path
    checkpoint: Path
    index_path: Path
    spec_file: Path
    num_neighbours: int = 2
    num_continuation_chunks: int = 1
    min_len: int = 128
    max_len: int = 128
    use_stale: bool = False
    nprobe: int | None = 16
    omp_threads: int | None = None
    export_neighbours: int = 10
    no_retriever: bool = False
    device: str | None = None


def build_prompt(tokenizer, question: str, device: str = "cpu") -> torch.LongTensor:
    input_ids = tokenizer([question], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    prefix_ids = tokenizer([PROMPT_PREFIX], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    suffix_ids = tokenizer([PROMPT_SUFFIX], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    max_question_len = 64 - len(prefix_ids[0]) - len(suffix_ids[0])
    if len(input_ids[0]) > max_question_len:
        input_ids = input_ids[:, -max_question_len:]
    len_to_fill = 64 - len(input_ids[0]) - len(prefix_ids[0]) - len(suffix_ids[0])
    input_ids = torch.cat([torch.zeros((1, len_to_fill), dtype=torch.int64, device=device), prefix_ids, input_ids, suffix_ids], dim=1)
    assert len(input_ids[0]) == 64
    return input_ids


class RetroQA:
    def __init__(self, settings: QASettings, encoder, tokenizer=None):
        self.settings = settings
        self.tokenizer = tokenizer or get_tokenizer()
        self.device = settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
        config = load_config(settings.retro_config)
        staleness_offset = 64 if settings.use_stale else 0
        if settings.no_retriever:
            self.retriever = DummyRetriever(
                num_neighbours=settings.num_neighbours,
                neighbour_len=config.chunk_size * (1 + settings.num_continuation_chunks),
            )
        else:
            self.retriever = FaissRetriever(
                index_dir=settings.index_path,
                spec_file=settings.spec_file,
                encoder=encoder,
                nprobe=settings.nprobe,
                omp_threads=settings.omp_threads,
                num_neighbours=settings.num_neighbours,
                num_continuation_chunks=settings.num_continuation_chunks,
                staleness_offset=staleness_offset,
                tokenizer=self.tokenizer,
            )
        self.model = load_retro(settings.checkpoint, config, retriever=self.retriever, device=self.device)
        self.model.to(self.device)

    def answer(self, question: str) -> dict[str, Any]:
        settings = self.settings
        row: dict[str, Any] = {"question": question, "answer_and_def_correct_predictions": []}
        input_ids = build_prompt(self.tokenizer, question, self.device)
        if settings.export_neighbours > 0 and not settings.no_retriever:
            retrieval_query = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
            embedding = self.retriever.encode([retrieval_query])
            distances, chunk_ids = self.retriever.index.search(embedding, settings.export_neighbours)
            row["retrieved_chunk_ids"] = [int(item) for item in chunk_ids[0]]
            row["retrieved_distances"] = [float(item) for item in distances[0]]
        kwargs = {"stale": True} if settings.use_stale else {}
        start = time.time()
        sequences = greedy_generate(
            self.model, input_ids, min_length_=settings.min_len, max_length=settings.max_len,
            no_repeat_ngram_size=3, pad_token_id=0, eos_token_id=1, use_cache=True, **kwargs,
        )
        row["generate_ms"] = (time.time() - start) * 1000
        row["sequence"] = [int(item) for item in sequences[0].tolist()]
        question_with_answer = self.tokenizer.decode(sequences[0])
        row["generated_answer"] = question_with_answer.split("Answer:")[1].strip()
        return row

    def answer_all(self, questions: Iterable[str]) -> list[dict[str, Any]]:
        return [self.answer(question) for question in questions]
