"""Late chunking: pooling matches the reference repository, alignment and embedder invariants."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rag_benchmark.techniques.experiment.late_chunking import pooling
from rag_benchmark.techniques.experiment.late_chunking.alignment import assign_tokens, t5_chunk_spans
from rag_benchmark.techniques.experiment.tests import reference_late_chunking as ref

REPO = Path(__file__).resolve().parents[5]
GOLDEN = Path(os.getenv("EXPERIMENT_GOLDEN_DIR", REPO / "artifacts" / "experiment" / "golden"))


class ContextModel(torch.nn.Module):
    """Toy contextual encoder: every output depends on all tokens of its window."""

    def forward(self, input_ids, attention_mask=None):
        x = torch.nn.functional.one_hot(input_ids % 7, 7).float() + input_ids[..., None].float() / 100
        context = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1)[None, :, None]
        return (context + x.mean(dim=1, keepdim=True),)


@pytest.mark.parametrize("n,macro,overlap", [(5, 0, 256), (30, 8, 3), (31, 10, 0), (100, 16, 15), (17, 17, 4), (64, 20, 10)])
def test_embed_with_overlap_matches_reference(n, macro, overlap):
    model = ContextModel()
    ids = torch.arange(n)[None, :] * 3 + 1
    mask = torch.ones_like(ids)
    expected = ref.embed_with_overlap(model, {"input_ids": ids, "attention_mask": mask}, macro, overlap) if macro > 0 else model(ids)[0]
    actual = pooling.embed_with_overlap(lambda i, m: model(i, m)[0], ids, mask, macro, overlap)
    assert actual.shape == (1, n, 7)
    assert torch.equal(actual, expected)


def test_macro_windows_cover_every_token_once():
    for n in range(1, 120):
        for macro, overlap in ((8, 3), (16, 0), (10, 9)):
            covered = []
            for k, (start, end) in enumerate(pooling.macro_windows(n, macro, overlap)):
                covered.extend(range(start + (overlap if k else 0), end))
            assert covered == list(range(n))
    with pytest.raises(ValueError):
        pooling.macro_windows(50, 8, 8)


def test_extend_special_tokens_and_chunked_pooling_match_reference():
    spans = [(0, 5), (5, 9), (9, 15)]
    for n_instr in (0, 3):
        assert pooling.extend_special_tokens(spans, n_instr) == ref.extend_special_tokens(spans, n_instr)
    emb = torch.randn(1, 20, 4)
    annotations = [(1, 4), (4, 4), (4, 19)]
    expected = ref.chunked_pooling((emb,), [annotations], max_length=12)[0]
    actual = pooling.chunked_pooling(emb[0], annotations, max_length=12)
    assert len(actual) == len(expected) and all(np.allclose(a, b) for a, b in zip(actual, expected))


def test_pool_groups_normalizes_and_keeps_empty():
    emb = torch.randn(6, 4)
    out = pooling.pool_groups(emb, [[0, 1], [], [2, 3, 4, 5]])
    assert out[1] is None
    np.testing.assert_allclose(np.linalg.norm(out[0]), 1, atol=1e-6)
    np.testing.assert_allclose(out[2], torch.nn.functional.normalize(emb[2:].mean(0), dim=0).numpy(), atol=1e-6)


def test_assign_tokens_special_and_prefix_rules():
    # prefix "q: " (3 chars) + text "aaa bbb ccc"; T5 chunks cover "aaa bbb" and "ccc"
    offsets = [(0, 0), (0, 2), (3, 6), (7, 10), (11, 14), (0, 0)]
    groups, unassigned = assign_tokens(offsets, [(0, 7), (8, 11), None], text_start=3)
    assert groups == [[0, 1, 2, 3], [4, 5], []] and unassigned == 0


@pytest.mark.skipif(not (GOLDEN / "db" / "chunks.npy").is_file(), reason="golden set missing")
def test_t5_spans_reproduce_chunks_npy():
    from rag_benchmark.techniques.experiment.piperag_modern.chunking import get_tokenizer

    tokenizer = get_tokenizer()
    texts = [json.loads(line)["text"] for line in (GOLDEN / "docs.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks, seq2chunk = np.load(GOLDEN / "db" / "chunks.npy"), np.load(GOLDEN / "db" / "seq2chunk.npy")
    bounds = list(seq2chunk) + [len(chunks)]
    for doc, text in enumerate(texts):
        t5 = t5_chunk_spans(tokenizer, text)
        assert np.array_equal(t5.token_ids, chunks[bounds[doc]:bounds[doc + 1]].astype(np.int64))
        live = [span for span in t5.char_spans if span]
        # Ordered. Neighbours may share one character when T5 splits it into several
        # pieces (e.g. byte fallback), so only starts/ends are required to be monotonic.
        assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(live, live[1:]))


@pytest.fixture(scope="module")
def jina():
    from rag_benchmark.techniques.experiment.encoders import load_encoder

    return load_encoder("jina-v2-small", device="cpu")


def test_jina_small_alibi_buffer_is_exact(jina):
    ids = torch.randint(1000, 20000, (1, 900), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    grown = jina.token_embeddings(ids, mask)          # buffer grew from 512 on demand
    encoder = jina.transformer.encoder
    encoder.register_buffer("alibi", encoder.rebuild_alibi_tensor(size=2048), persistent=False)
    encoder._current_alibi_size = 2048
    assert torch.equal(grown, jina.token_embeddings(ids, mask))
    assert jina.transformer.embeddings.token_type_ids.shape[1] == 8192


@pytest.mark.skipif(not (GOLDEN / "db" / "chunks.npy").is_file(), reason="golden set missing")
def test_late_embedder_invariants(jina):
    from rag_benchmark.techniques.experiment.late_chunking.embedder import embed_late
    from rag_benchmark.techniques.experiment.piperag_modern.chunking import get_tokenizer

    texts = [json.loads(line)["text"] for line in (GOLDEN / "docs.jsonl").read_text(encoding="utf-8").splitlines()][:3]
    chunks, seq2chunk = np.load(GOLDEN / "db" / "chunks.npy"), np.load(GOLDEN / "db" / "seq2chunk.npy")
    n = int(seq2chunk[3])
    full, stats = embed_late(jina, get_tokenizer(), texts, chunks[:n], seq2chunk[:3], macro_size=8192, overlap=256)
    assert full.shape == (n, jina.dim) and full.dtype == np.float16
    np.testing.assert_allclose(np.linalg.norm(full.astype(np.float32), axis=1), 1, atol=2e-3)
    assert stats.long_documents == 0 and stats.unassigned_tokens == 0
    # long late chunking with small windows changes the context, so embeddings change but stay close
    windowed, wstats = embed_late(jina, get_tokenizer(), texts, chunks[:n], seq2chunk[:3], macro_size=128, overlap=32)
    assert wstats.long_documents > 0 and wstats.forward_windows > stats.forward_windows
    cos = (full.astype(np.float32) * windowed.astype(np.float32)).sum(1)
    assert 0.5 < cos.mean() < 0.9999


BERLIN = ("Berlin is the capital and largest city of Germany, both by area and by population. Its more than 3.85 "
          "million inhabitants make it the European Union's most populous city, as measured by population within "
          "city limits. The city is also one of the states of Germany, and is the third smallest state in the "
          "country in terms of area.")
# README of jina-ai/late-chunking (jina-embeddings-v2-base-en): (naive, late) cosine to "Berlin".
README_BERLIN = [(0.84862185, 0.849546), (0.7084338, 0.82489026), (0.7534553, 0.84980094)]


@pytest.mark.skipif(os.getenv("EXPERIMENT_SKIP_BERLIN") == "1", reason="downloads jina-embeddings-v2-base-en")
def test_berlin_example_reproduces_readme():
    from transformers import AutoModel, AutoTokenizer

    name, revision = "jinaai/jina-embeddings-v2-base-en", "322d4d7e2f35e84137961a65af894fda0385eb7a"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    # The text has < 512 tokens; a 512 ALiBi buffer gives the same values with ~3 GB less RAM.
    model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True, max_position_embeddings=512,
                                      code_revision="f3ec4cf7de7e561007f27c9efc7148b0bd713f81").eval()
    chunks, spans = ref.chunk_by_sentences(BERLIN, tokenizer)
    cos = lambda x, y: float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    with torch.no_grad():
        naive = model.encode(chunks)
        berlin = model.encode("Berlin")
        inputs = tokenizer(BERLIN, return_tensors="pt")
        hidden = pooling.embed_with_overlap(lambda i, m: model(input_ids=i, attention_mask=m)[0],
                                            inputs["input_ids"], inputs["attention_mask"], 0, 0)[0]
    late = pooling.chunked_pooling(hidden, spans)
    for (exp_naive, exp_late), n_emb, l_emb in zip(README_BERLIN, naive, late):
        assert abs(cos(berlin, n_emb) - exp_naive) < 5e-3
        assert abs(cos(berlin, l_emb) - exp_late) < 5e-3

    # Same text through this package's character alignment (adds [CLS]/[SEP] to the edge chunks).
    char_spans, start = [], 0
    for chunk in chunks:
        begin = BERLIN.index(chunk.strip(), start)
        char_spans.append((begin, begin + len(chunk.strip())))
        start = begin + len(chunk.strip())
    encoded = tokenizer(BERLIN, return_offsets_mapping=True)
    groups, _ = assign_tokens([tuple(o) for o in encoded["offset_mapping"]], char_spans)
    ours = pooling.pool_groups(hidden, groups)
    for (exp_naive, exp_late), emb in zip(README_BERLIN[1:], ours[1:]):
        assert cos(berlin, emb) > exp_naive + 0.05 and abs(cos(berlin, emb) - exp_late) < 0.03
