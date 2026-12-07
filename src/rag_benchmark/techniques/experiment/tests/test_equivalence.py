"""Gates G1-G5: the port on transformers>=4.43 against the vendored code on transformers 4.21.

The golden set is built by ``tools/make_golden.sh`` (vendored scripts, legacy
interpreter, tiny random RETRO checkpoint). Tests skip when it is absent.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[5]
GOLDEN = Path(os.getenv("EXPERIMENT_GOLDEN_DIR", REPO / "artifacts" / "experiment" / "golden"))
pytestmark = pytest.mark.skipif(not (GOLDEN / "golden.json").is_file(), reason=f"golden set missing: {GOLDEN}")


@pytest.fixture(scope="module")
def golden():
    return json.loads((GOLDEN / "golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def minilm():
    from rag_benchmark.techniques.experiment.encoders import load_encoder

    return load_encoder("minilm", device="cpu")


def _lines(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_g1_tokenize_and_chunk_byte_identical(tmp_path):
    from rag_benchmark.techniques.experiment.piperag_modern.chunking import tokenize_and_chunk

    for corpus, directory in (("docs.jsonl", "db"), ("holdout.jsonl", "val")):
        out = tmp_path / directory
        tokenize_and_chunk(_lines(GOLDEN / corpus), out)
        for name in ("chunks.npy", "seq2chunk.npy", "chunk2seq.npy"):
            expected, actual = np.load(GOLDEN / directory / name), np.load(out / name)
            assert expected.dtype == actual.dtype and np.array_equal(expected, actual), (directory, name)


def test_g4_naive_minilm_embeddings_and_neighbours(golden, minilm):
    import faiss

    from rag_benchmark.techniques.experiment.late_chunking.embedder import embed_naive
    from rag_benchmark.techniques.experiment.piperag_modern.chunking import get_tokenizer

    chunks = np.load(GOLDEN / "db" / "chunks.npy")
    actual, _ = embed_naive(minilm, get_tokenizer(), chunks)
    expected = np.load(GOLDEN / "db" / "embeddings.npy")
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    cos = (actual.astype(np.float32) * expected.astype(np.float32)).sum(1)
    assert cos.min() >= 0.9999, cos.min()

    texts = json.loads((GOLDEN / "golden_query_texts.json").read_text(encoding="utf-8"))
    queries = minilm.encode_queries(texts)
    golden_queries = np.load(GOLDEN / "golden_query_embeddings.npy")
    assert np.abs(queries - golden_queries).max() < 1e-5
    index = faiss.read_index(str(GOLDEN / "db" / f"{golden['index_type']}_populated.index"))
    index.nprobe = golden["nprobe"]
    assert np.array_equal(index.search(queries, 10)[1], index.search(golden_queries, 10)[1])


def test_g3_logits(golden):
    import torch

    from rag_benchmark.techniques.experiment.piperag_modern.checkpoint import load_config, load_retro

    model = load_retro(GOLDEN / "model_tiny.ckpt", load_config(GOLDEN / "retro_tiny.json"))
    inputs = torch.load(GOLDEN / "golden_logits_inputs.pt")
    with torch.no_grad():
        logits = model(inputs["input_ids"], inputs["neighbour_ids"]).logits[0]
    expected = np.load(GOLDEN / "golden_logits.npy")
    assert np.abs(logits[[0, 63, 64, 127]].numpy() - expected).max() < 1e-4


@pytest.mark.parametrize("variant,stale", [("retro", False), ("piperag", True)])
def test_g2_generation_identical(golden, minilm, variant, stale):
    from rag_benchmark.techniques.experiment.piperag_modern.qa import QASettings, RetroQA

    index_type = golden["index_type"]
    qa = RetroQA(QASettings(
        retro_config=GOLDEN / "retro_tiny.json", checkpoint=GOLDEN / "model_tiny.ckpt",
        index_path=GOLDEN / "db" / f"{index_type}_populated.index", spec_file=GOLDEN / "db" / "index.spec.json",
        min_len=golden["total_length"], max_len=golden["total_length"], use_stale=stale,
        nprobe=golden["nprobe"], export_neighbours=10, device="cpu",
    ), minilm)
    expected = [json.loads(line) for line in (GOLDEN / f"answers_{variant}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in expected:
        actual = qa.answer(row["question"])
        assert actual["retrieved_chunk_ids"] == row["retrieved_chunk_ids"]
        assert np.allclose(actual["retrieved_distances"], row["retrieved_distances"], atol=1e-4)
        assert actual["generated_answer"] == row["generated_answer"], row["question"]


@pytest.mark.parametrize("mode", ["original", "stale", "no_retrieval", "one_retrieval"])
def test_g5_perplexity(golden, minilm, mode):
    from rag_benchmark.techniques.experiment.piperag_modern.perplexity import evaluate_perplexity

    result = evaluate_perplexity(
        GOLDEN / "val" / "val.spec.json", GOLDEN / "retro_tiny.json", GOLDEN / "model_tiny.ckpt", minilm,
        mode=mode, max_len=golden["ppl_max_len"], nprobe=golden["nprobe"], batch_size=2, device="cpu",
    )
    expected = math.exp(golden["perplexity"][mode]["test_loss"])
    assert abs(result["perplexity"] - expected) / expected < 1e-3, (result, expected)
