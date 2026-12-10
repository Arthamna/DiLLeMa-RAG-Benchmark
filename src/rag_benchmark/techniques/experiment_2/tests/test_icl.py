"""RETRO-ICL unit tests (PLAN.md §2, §4, §6). No LLM and no RETRO checkpoint; the T5 tokenizer must be cached."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rag_benchmark.shared.config import GenerationSpec
from rag_benchmark.shared.metrics import bleu_variant
from rag_benchmark.shared.records import DocumentRecord
from rag_benchmark.techniques.dillema.generation import base_prompt
from rag_benchmark.techniques.experiment_2.analysis import _bleu, _bleu_stats, compare_group
from rag_benchmark.techniques.experiment_2.config import ExperimentConfig, ICLConfig
from rag_benchmark.techniques.experiment_2.icl.context import ContextPacker
from rag_benchmark.techniques.experiment_2.icl.pipeline import (
    CollectionResources, RetroICLPipeline, timed_latency,
)
from rag_benchmark.techniques.experiment_2.icl.retriever import RetroChunkRetriever
from rag_benchmark.techniques.experiment_2.piperag_modern.chunking import tokenize_and_chunk
from rag_benchmark.techniques.experiment_2.runner import _document_evidence, icl_technique_name

REPO = Path(__file__).resolve().parents[5]


@pytest.fixture(scope="module")
def t5():
    from rag_benchmark.techniques.experiment_2.piperag_modern.chunking import get_tokenizer

    try:
        return get_tokenizer()
    except Exception as exc:  # offline machine without the t5-base tokenizer cached
        pytest.skip(f"t5-base tokenizer unavailable: {exc}")


def _documents() -> list[DocumentRecord]:
    long_text = " ".join(f"Sentence {i} about the {{curly}} England data rate of 54 Mbit/s." for i in range(60))
    return [
        DocumentRecord("doc-a", "its", "id", "Doc A", long_text, "a.md"),
        DocumentRecord("doc-b", "its", "id", "Doc B", "Short note: James I ruled England in 1616.", "b.md"),
    ]


def _packer(t5, tmp_path, source="offsets"):
    docs = _documents()
    tokenize_and_chunk([d.text for d in docs], tmp_path, 64, t5)
    return docs, ContextPacker(docs, np.load(tmp_path / "seq2chunk.npy"), np.load(tmp_path / "chunk2seq.npy"),
                               t5, continuation_chunks=1, chunk_size=64, source=source)


# ------------------------------------------------------------------ context (PLAN §2.2, stage 2)

def test_offsets_are_exact_substrings_without_unk(t5, tmp_path):
    docs, packer = _packer(t5, tmp_path)
    total = len(packer.chunk2seq)
    for chunk_id in range(total):
        item = packer.neighbour(chunk_id, 1)
        assert item.source == "offsets"
        assert item.text and item.text in docs[item.document].text
        assert "<unk>" not in item.text
    assert "{curly}" in packer.neighbour(0, 1).text
    # T5 has no '{' / '}': decoding turns them into <unk> (dropped by skip_special_tokens); offsets keep them.
    _, decode = _packer(t5, tmp_path / "d", source="decode")
    assert "{" not in decode.neighbour(0, 1).text


def test_neighbour_is_chunk_plus_continuation_within_document(t5, tmp_path):
    docs, packer = _packer(t5, tmp_path)
    first_b = int(packer.seq2chunk[1])
    last_a = first_b - 1
    # continuation never crosses into the next document
    assert packer.neighbour(last_a, 1).document == 0
    one = packer.neighbour(0, 1)
    nxt = packer.neighbour(1, 1)
    assert one.start == 0 and one.end > nxt.start  # chunk 0 + continuation 1 overlaps chunk 1
    assert packer.neighbour(first_b, 1).text == docs[1].text.strip()


def test_pack_merges_overlapping_neighbours_and_labels_sources(t5, tmp_path):
    docs, packer = _packer(t5, tmp_path)
    first_b = int(packer.seq2chunk[1])
    packed = packer.pack([0, 1, first_b])
    assert packed.blocks == 2
    assert packed.text.startswith("Source: Doc A\n")
    assert "\n\n---\n\nSource: Doc B\nShort note" in packed.text
    assert packed.diagnostics["context_unk"] == 0
    assert packed.diagnostics["context_sources"] == {"offsets": 3}


# ------------------------------------------------------------------ retriever (PLAN §2.1, stage 1)

class _Encoder:
    dim = 4

    def __init__(self, vectors):
        self.vectors = vectors
        self.seen = []

    def encode_queries(self, texts):
        self.seen.extend(texts)
        return np.asarray([self.vectors[t] for t in texts], dtype=np.float32)


def _flat_index(n=30, dim=4, seed=0):
    import faiss

    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, dim)).astype(np.float32)
    index = faiss.IndexFlatL2(dim)
    index.add(data)
    return index, data


def test_topk_is_prefix_of_export_ranking():
    index, data = _flat_index()
    encoder = _Encoder({"q": data[3] + 0.01})
    retriever = RetroChunkRetriever(index, encoder, nprobe=None, query_mode="question")
    hit = retriever.retrieve("q", 2)
    _, vector, _ = retriever.embed("q")
    export, _, _ = retriever.search(vector, 10)
    assert hit.chunk_ids == export[:2] and hit.chunk_ids[0] == 3
    assert set(hit.timings) == {"embedding_latency_ms", "search_latency_ms", "retrieval_latency_ms"}


def test_retro_prompt_query_matches_retro_export(t5):
    """Same query string as runner._retrieval_rows (the RETRO neighbour export)."""

    from rag_benchmark.techniques.experiment_2.piperag_modern.qa import build_prompt

    index, _ = _flat_index()
    question = "who was the ruler of england in 1616"
    expected = t5.decode(build_prompt(t5, question)[0], skip_special_tokens=True)
    retriever = RetroChunkRetriever(index, _Encoder({}), nprobe=None, query_mode="retro_prompt", tokenizer=t5)
    assert retriever.query_text(question) == expected
    assert expected.startswith("Question: ") and expected.rstrip().endswith("Answer:")


# ------------------------------------------------------------------ pipeline (PLAN §2.3, stage 3)

class _Runtime:
    kind = "fake"

    def __init__(self, answer="James I"):
        self.answer = answer
        self.prompts = []

    def generate_prompt(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def _pipeline(t5, tmp_path, k=2, runtime=None):
    docs, packer = _packer(t5, tmp_path)
    index, data = _flat_index(n=len(packer.chunk2seq))
    first_b = int(packer.seq2chunk[1])
    encoder = _Encoder({"who ruled england in 1616": data[first_b]})
    retriever = RetroChunkRetriever(index, encoder, nprobe=None, query_mode="question")
    chunk2seq = packer.chunk2seq

    def evidence(ids, distances, used):
        return _document_evidence(ids, distances, chunk2seq, docs, used=used)

    runtime = runtime or _Runtime()
    return RetroICLPipeline("retro_icl_k2_test", {"its": CollectionResources(retriever, packer, evidence)},
                            runtime, k=k, export_neighbours=10), runtime, docs


def test_pipeline_uses_dillema_prompt_and_reports_stages(t5, tmp_path):
    pipeline, runtime, docs = _pipeline(t5, tmp_path)
    result = pipeline.answer("its", "who ruled england in 1616")
    assert result.prediction == "James I"
    assert runtime.prompts == [base_prompt("who ruled england in 1616", result.context)]
    assert "Source: Doc B" in result.context
    assert result.evidence[0].source_id == "doc-b" and result.evidence[0].metadata["used_by_generator"]
    d = result.diagnostics
    assert d["k"] == 2 and len(d["generator_chunk_ids"]) == 2 and d["export_chunks"] == 10
    assert timed_latency(d) == pytest.approx(sum(d[key] for key in (
        "embedding_latency_ms", "search_latency_ms", "context_latency_ms", "generation_latency_ms")), abs=0.01)


def test_pipeline_rejects_bad_k(t5, tmp_path):
    with pytest.raises(ValueError):
        _pipeline(t5, tmp_path, k=0)


# ------------------------------------------------------------------ config and naming (PLAN §2.4, §2.5)

def test_icl_config_parsing():
    cfg = ICLConfig.from_dict({"k": [2, 4, 8], "rerank": True, "rerank_candidates": 40})
    assert cfg.k == (2, 4, 8) and cfg.suffix() == "_rerank40"
    assert ICLConfig.from_dict({"k": 2, "query_mode": "question"}).suffix() == "_qquestion"
    for bad in ({"k": [0]}, {"k": [2, 2]}, {"query_mode": "x"}, {"rerank": True, "rerank_candidates": 1, "k": [4]}):
        with pytest.raises(ValueError):
            ICLConfig.from_dict(bad)


def test_technique_names():
    assert icl_technique_name(2, "naive_minilm", "", "qwen", "qwen") == "retro_icl_k2_naive_minilm"
    assert icl_technique_name(2, "naive_minilm", "", "qwen_small", "qwen") == "retro_icl_k2_naive_minilm__qwen_small"


@pytest.mark.parametrize("dataset", ["its", "uniqa", "nq_open"])
def test_shipped_configs_share_dillema_generator(dataset, monkeypatch):
    source = REPO / "configs" / "experiments"
    cfg_path = source / f"{dataset}_retro_icl.yaml"
    raw_source = __import__("yaml").safe_load(cfg_path.read_text())["source"]
    if not (source / raw_source).exists():
        pytest.skip(f"dataset source missing locally: {raw_source}")
    monkeypatch.delenv("RAG_GENERATOR_PROFILE", raising=False)
    monkeypatch.setenv("HF_MODEL_NAME", "/models/main")
    monkeypatch.setenv("HF_MODEL_NAME_SMALL", "/models/small")
    cfg = ExperimentConfig.load(cfg_path)
    assert cfg.generators == ("retro_icl",) and cfg.icl.k == (2, 4, 8)
    dillema = GenerationSpec.from_dict(__import__("yaml").safe_load((source / f"{dataset}.yaml").read_text())["generator"])
    assert cfg.generation_spec().fingerprint() == dillema.fingerprint()
    small = cfg.generation_spec("qwen_small")
    assert small.profile == "qwen_small" and small.model == "/models/small" and small.quantization == "none"
    monkeypatch.setenv("RAG_GENERATOR_PROFILE", "qwen")
    with pytest.raises(ValueError):
        cfg.generation_spec("qwen_small")


def test_env_profile_override_for_dillema(monkeypatch):
    block = {"active": "qwen", "profiles": {
        "qwen": {"backend": "huggingface", "model": "/m/main", "temperature": 0},
        "qwen_small": {"backend": "huggingface", "model": "/m/small", "temperature": 0, "quantization": "none"}}}
    monkeypatch.delenv("RAG_GENERATOR_PROFILE", raising=False)
    assert GenerationSpec.from_dict(block).model == "/m/main"
    monkeypatch.setenv("RAG_GENERATOR_PROFILE", "qwen_small")
    assert GenerationSpec.from_dict(block).model == "/m/small"


# ------------------------------------------------------------------ analysis (PLAN §4, §6)

def _records(predictions, latency, technique="t"):
    refs = [["14 December 1972", "December 1972"], ["Bobby Scott"], ["one season"], ["2017"], ["James I"]] * 8
    return [{"id": f"q{i}", "dataset": "its", "language": "id", "question": f"question {i}",
             "references": refs[i], "prediction": predictions[i], "latency_ms": latency[i],
             "technique": technique, "model_fingerprint": "m", "diagnostics": {}} for i in range(len(refs))]


def test_bleu_from_stats_equals_metrics_bleu():
    preds = ["It was in December 1972 UTC.", "Bobby", "one", "The Eagles won in 2017", "King James I"] * 8
    rows = _records(preds, [1.0] * 40)
    for content in (False, True):
        assert _bleu(_bleu_stats(rows, content)) == pytest.approx(bleu_variant(rows, content)["score"], abs=1e-9)


def test_threshold_decision():
    preds = ["It was in December 1972 UTC.", "Bobby Scott wrote it", "one season", "2017", "James I"] * 8
    base = _records(preds, [100.0 + i for i in range(40)])
    same_fast = _records(preds, [50.0 + i for i in range(40)])
    verdict = compare_group(base, same_fast, samples=200)
    assert verdict["BLEU_raw"]["ratio_ci95"]["low"] == pytest.approx(1.0)
    assert verdict["latency_ms"]["pass"] and verdict["pass"]
    worse = _records(["no idea"] * 40, [50.0] * 40)
    assert not compare_group(base, worse, samples=200)["pass"]
    slower = _records(preds, [500.0] * 40)
    assert not compare_group(base, slower, samples=200)["pass"]
