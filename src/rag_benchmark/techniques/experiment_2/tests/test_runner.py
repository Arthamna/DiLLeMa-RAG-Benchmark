"""Config parsing and evidence mapping (no models needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rag_benchmark.shared.records import DocumentRecord
from rag_benchmark.techniques.experiment.config import ExperimentConfig, Variant
from rag_benchmark.techniques.experiment.piperag_modern.generation import greedy_generate, no_repeat_ngram
from rag_benchmark.techniques.experiment.runner import _document_evidence

REPO = Path(__file__).resolve().parents[5]


def test_shipped_config_loads():
    cfg = ExperimentConfig.load(REPO / "configs" / "experiments" / "its_late_chunking.yaml")
    assert [v.name for v in cfg.variants] == ["naive_minilm", "late_minilm", "naive_jina", "late_jina"]
    assert cfg.variant("late_jina").macro_size == 8192 and cfg.variant("late_jina").overlap == 256
    assert cfg.total_length == 128 and cfg.generators == ("retro", "piperag")


def test_variant_validation():
    assert Variant.from_dict({"name": "x", "encoder": "minilm", "chunking": "late"}).macro_size == 512
    with pytest.raises(ValueError):
        Variant.from_dict({"name": "x", "encoder": "minilm", "chunking": "late", "macro_size": 1024})
    with pytest.raises(ValueError):
        Variant.from_dict({"name": "x", "encoder": "minilm", "chunking": "late", "macro_size": 256, "overlap": 256})
    with pytest.raises(ValueError):
        Variant.from_dict({"name": "x", "encoder": "bge", "chunking": "naive"})


def test_document_evidence_keeps_first_occurrence():
    docs = [DocumentRecord(id=f"d{i}", dataset="its", language="id", title="", text="t", source_path=f"p{i}")
            for i in range(3)]
    chunk2seq = np.array([0, 0, 1, 1, 2])
    evidence = _document_evidence([1, 0, 3, 4, 2], [0.1, 0.2, 0.3, 0.4, 0.5], chunk2seq, docs)
    assert [e.source_id for e in evidence] == ["d0", "d1", "d2"]
    assert [e.metadata["chunk_rank"] for e in evidence] == [1, 3, 4]
    assert [e.metadata["used_by_generator"] for e in evidence] == [True, False, False]


def test_no_repeat_ngram_bans_like_transformers_4_21():
    ids = torch.tensor([[5, 6, 7, 5, 6]])
    scores = no_repeat_ngram(ids, torch.zeros(1, 10), 3)
    assert scores[0, 7] == -float("inf") and torch.isfinite(scores[0, [0, 1, 2, 3, 4, 5, 6, 8, 9]]).all()


class _Toy(torch.nn.Module):
    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids, **kwargs):
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 6)
        logits[..., 1] = 10.0           # EOS wins whenever allowed
        logits[..., 3] = 5.0
        return type("O", (), {"logits": logits})()


def test_greedy_min_length_blocks_eos_then_stops():
    out = greedy_generate(_Toy(), torch.tensor([[2, 2]]), min_length_=4, max_length=10, no_repeat_ngram_size=0)
    assert out.tolist() == [[2, 2, 3, 3, 1]]
    out = greedy_generate(_Toy(), torch.tensor([[2, 2]]), min_length_=8, max_length=8, no_repeat_ngram_size=0)
    assert out.shape[1] == 8 and 1 not in out.tolist()[0]
