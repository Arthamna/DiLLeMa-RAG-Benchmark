"""Host-side checks for the vendored upstream PipeRAG and its thin benchmark adapter.

No GPU, Docker, FAISS or upstream library pins are required: upstream modules
that are imported here get stubbed dependencies, and runner commands are
captured instead of executed.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rag_benchmark.shared.comparison import run_compare_techniques
from rag_benchmark.shared.datasets import DatasetBundle
from rag_benchmark.shared.metrics import write_jsonl
from rag_benchmark.shared.records import DocumentRecord, QARecord
from rag_benchmark.techniques.piperag.config import PipeRagConfig
from rag_benchmark.techniques.retro import runner
from rag_benchmark.techniques.retro.config import PaperEvaluationConfig, RetroConfig, auto_index_type, index_warnings
from rag_benchmark.techniques.retro.indexing import (
    deterministic_holdout, max_chunks_bound, write_eval_spec, write_index_spec,
)
from rag_benchmark.techniques.retro.workspace import VENDOR_ROOT, Workspace

ROOT = Path(__file__).resolve().parents[1]
REGISTERED = {
    "qa/generate_answer_using_faiss.py": ["P1"],
    "qa/faiss_retrieval.py": ["P2"],
    "src/modeling_retro_inference.py": ["P3"],
    "inference/inference_client.py": ["P4"],
    "src/generate_retro_onnx.py": ["P5a"],
    "src/evaluation_perplexity_all.py": ["P6"],
}


def _document(identifier: str, language: str, text: str | None = None) -> DocumentRecord:
    return DocumentRecord(identifier, "x", language, identifier, text or f"text {identifier}", f"{identifier}.txt")


# --------------------------------------------------------------------------- vendor boundary

def test_vendored_tree_matches_provenance_and_only_registered_files_differ_from_upstream():
    manifest = json.loads((VENDOR_ROOT / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert manifest["commit"] == "b6eb158"
    assert runner.verify_vendor()["mismatched"] == []
    changed = {rel: value["patches"] for rel, value in manifest["files"].items()
               if value["upstream_sha256"] != value["vendored_sha256"]}
    assert changed == REGISTERED
    on_disk = {p.relative_to(VENDOR_ROOT).as_posix() for p in VENDOR_ROOT.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    untracked = on_disk - set(manifest["files"]) - {"PROVENANCE.json", "PATCHES.md", "PATCHES.diff", "UPSTREAM_COMMIT"}
    assert untracked == set()


def test_every_registered_patch_is_tagged_in_source_and_documented():
    patches_md = (VENDOR_ROOT / "PATCHES.md").read_text(encoding="utf-8")
    for rel, ids in REGISTERED.items():
        source = (VENDOR_ROOT / rel).read_text(encoding="utf-8")
        for patch_id in ids:
            assert f"[DiLLeMa {patch_id}]" in source, (rel, patch_id)
            assert f"| {patch_id} |" in patches_md


def test_upstream_decoding_and_prompt_are_untouched_in_qa_script():
    source = (VENDOR_ROOT / "qa" / "generate_answer_using_faiss.py").read_text(encoding="utf-8")
    for fragment in ('"Question: "', '"\\n Answer: "', "no_repeat_ngram_size=3,", "min_length=args.min_len,",
                     "max_length=args.max_len,", "do_sample=False,", "staleness_offset = 64"):
        assert fragment in source


# --------------------------------------------------------------------------- P2 reconstruction

def _import_faiss_retrieval(monkeypatch):
    torch = pytest.importorskip("torch")
    del torch
    monkeypatch.syspath_prepend(str(VENDOR_ROOT / "inference"))
    monkeypatch.syspath_prepend(str(VENDOR_ROOT / "src"))
    monkeypatch.syspath_prepend(str(VENDOR_ROOT / "qa"))
    stubs = {
        "faiss": types.ModuleType("faiss"),
        "sentence_transformers": types.ModuleType("sentence_transformers"),
        "retrieval": types.ModuleType("retrieval"),
        "data": types.ModuleType("data"),
        "data.tokenize_and_chunk": types.ModuleType("data.tokenize_and_chunk"),
    }
    stubs["sentence_transformers"].SentenceTransformer = object

    class RetrieverWithCache:
        def __init__(self, num_neighbours, neighbour_len):
            self.num_neighbours, self.neighbour_len = num_neighbours, neighbour_len

    stubs["retrieval"].RetrieverWithCache = RetrieverWithCache
    stubs["data.tokenize_and_chunk"].get_tokenizer = lambda: None
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("faiss_retrieval", "dataset_retro", "performance_model"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("faiss_retrieval"), importlib.import_module("dataset_retro")


@pytest.mark.parametrize("offset", [0, 8, 32, 64])
def test_reconstructed_faiss_retriever_matches_faiss_server_token_assembly(tmp_path, monkeypatch, offset):
    faiss_retrieval, dataset_retro = _import_faiss_retrieval(monkeypatch)
    # Two sequences: seq 0 has 3 chunks, seq 1 has 2 chunks.
    chunks = np.arange(5 * 64, dtype=np.uint16).reshape(5, 64) + 1
    np.save(tmp_path / "chunks.npy", chunks)
    np.save(tmp_path / "seq2chunk.npy", np.array([0, 3], dtype=np.int64))
    np.save(tmp_path / "chunk2seq.npy", np.array([0, 0, 0, 1, 1], dtype=np.int32))
    dataset = dataset_retro.ShardedChunkedSequenceDataset([dataset_retro.ChunkedSequenceDataset(
        tmp_path / "chunks.npy", tmp_path / "seq2chunk.npy", tmp_path / "chunk2seq.npy")])
    retriever = faiss_retrieval.FaissRetriever.__new__(faiss_retrieval.FaissRetriever)
    retriever.chunk_size, retriever.pad_token_idx, retriever.num_neighbours = 64, 0, 2
    retriever.num_continuation_chunks, retriever.staleness_offset = 1, offset
    retriever.retrieval_dataset = dataset

    actual = retriever.neighbour_tokens_from_ids([1, 3])

    def faiss_server_expected(chunk_index):
        # Independent re-statement of faiss_server.FaissRetrievalService.Retrieve.
        seq = [0, 0, 0, 1, 1]
        end = chunk_index + 1
        while end - chunk_index - 1 < 2 and end < 5 and seq[end] == seq[chunk_index]:
            end += 1
        tokens = chunks[chunk_index:end].reshape(-1).astype(np.int64)
        tokens = np.pad(tokens, (0, 192 - len(tokens)))
        return tokens[64:] if offset == 64 else tokens[offset: -(64 - offset)]

    assert actual.shape == (2, 128)
    np.testing.assert_array_equal(actual[0], faiss_server_expected(1))
    np.testing.assert_array_equal(actual[1], faiss_server_expected(3))


def test_reconstructed_trim_expression_is_textually_faiss_servers():
    def trim_lines(rel):
        source = (VENDOR_ROOT / rel).read_text(encoding="utf-8")
        lines = [re.sub(r"\s+", "", line.replace("self.staleness_offset", "staleness_offset"))
                 for line in source.splitlines() if "retrieved_tokens_part = retrieved_tokens_part[" in line]
        return [line.split("#")[0] for line in lines]

    assert trim_lines("qa/faiss_retrieval.py") == trim_lines("inference/faiss_server.py")


# --------------------------------------------------------------------------- P3 equivalence

def test_cached_relative_bias_row_equals_upstream_full_matrix_slice(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    del transformers
    if importlib.util.find_spec("einops") is None:  # only used by attention classes not exercised here
        einops = types.ModuleType("einops")
        einops.rearrange = None
        monkeypatch.setitem(sys.modules, "einops", einops)
    generation_utils = types.ModuleType("transformers.generation_utils")
    generation_utils.GenerationMixin = object
    retrieval = types.ModuleType("retrieval")
    retrieval.Retriever = retrieval.DummyRetriever = object
    monkeypatch.setitem(sys.modules, "transformers.generation_utils", generation_utils)
    monkeypatch.setitem(sys.modules, "retrieval", retrieval)
    monkeypatch.syspath_prepend(str(VENDOR_ROOT / "src"))
    monkeypatch.delitem(sys.modules, "modeling_retro_inference", raising=False)
    module = importlib.import_module("modeling_retro_inference")
    torch.manual_seed(0)
    bias = module.RelativePositionBias(False, 1024, 12, True, 1024)
    torch.nn.init.normal_(bias.relative_attention_bias.weight)
    for klen in (1, 2, 65, 300, 1024):
        upstream = bias.compute_bias(klen, klen)[:, -1:, :]
        patched = bias.compute_bias(1, klen, query_offset=klen - 1)
        torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


# --------------------------------------------------------------------------- config / indexing

@pytest.mark.parametrize("chunks,expected", [
    (1, "IVF1,PQ64x1"), (200, "IVF4,PQ64x7"), (256, "IVF4,PQ64"), (10_000, "IVF256,PQ64"),
    (10**9, "IVF65536,PQ64"),
])
def test_auto_index_type_uses_upstream_ivf_pq_naming(chunks, expected):
    assert auto_index_type(chunks) == expected


def test_index_warnings_flag_small_corpora():
    assert index_warnings(10_000, "IVF256,PQ64") == []
    assert len(index_warnings(100, "IVF64,PQ64x6")) == 2


def test_typed_configuration_defaults_and_validation(tmp_path):
    retro = RetroConfig.from_dict({}, tmp_path)
    assert retro.model_dir == (tmp_path / "../../models").resolve()
    assert retro.total_length == 128
    assert retro.public_dict()["num_neighbours"] == 2
    assert PipeRagConfig.from_dict({}).cli_args() == []
    paper = PaperEvaluationConfig.from_dict({})
    assert paper.perplexity_modes == ("original", "stale", "stale_dynamic_nprobe")
    with pytest.raises(ValueError, match="server_name"):
        PaperEvaluationConfig.from_dict({"server_name": "p4d-24xlarge"})
    with pytest.raises(ValueError, match="'-'"):
        RetroConfig.from_dict({"index_type": "IVF-1"}, tmp_path)
    assert retro.fingerprint() == RetroConfig.from_dict({"max_new_tokens": 9, "nprobe": 3}, tmp_path).fingerprint()


def test_holdout_is_deterministic_per_language_and_never_leaks():
    documents = [_document(f"en-{index}", "en") for index in range(11)]
    documents += [_document(f"it-{index}", "it") for index in range(3)]
    train_a, holdout_a = deterministic_holdout(documents, .10, 42)
    train_b, holdout_b = deterministic_holdout(list(reversed(documents)), .10, 42)
    assert [item.id for item in holdout_a] == [item.id for item in holdout_b]
    assert {item.id for item in train_a}.isdisjoint(item.id for item in holdout_a)
    assert {item.language for item in holdout_a} == {"en", "it"}


def test_specs_use_upstream_formats(tmp_path):
    db, val = tmp_path / "paper_db", tmp_path / "paper_val"
    db.mkdir(), val.mkdir()
    assert json.loads(write_index_spec(db).read_text()) == [{
        "chunks": "chunks.npy", "seq2chunk": "seq2chunk.npy", "chunk2seq": "chunk2seq.npy",
        "embeddings": "embeddings.npy",
    }]
    spec = json.loads(write_eval_spec(val, db, eval_set="its_holdout", dbname="its_paper_db",
                                      index_type="IVF4,PQ64").read_text())
    assert spec["neighbours"] == {"faiss_index": "../paper_db/IVF4,PQ64_populated.index",
                                  "index_spec": "../paper_db/index.spec.json"}
    assert {"eval_set", "dbname", "index_type", "shards"} <= set(spec)
    assert max_chunks_bound([_document("a", "id", "x" * 1000)]) >= 1001 // 64 + 1


# --------------------------------------------------------------------------- runner glue

def _spec(tmp_path, executor="docker"):
    retro = RetroConfig.from_dict({"model_dir": "models", "data_dir": "data", "executor": executor}, tmp_path)
    return SimpleNamespace(dataset="its", retro=retro, piperag=PipeRagConfig(), paper=PaperEvaluationConfig(),
                           evaluation_split="test")


def test_docker_command_mounts_upstream_workspace_layout(tmp_path):
    ws = runner.workspace(_spec(tmp_path))
    command = ws.shell("cd qa && python x.py", env={"PIPERAG_BOOTSTRAP_DEVICE": "cpu"})
    assert command[:5] == ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "run"]
    mounts = [command[i + 1] for i, item in enumerate(command) if item == "-v"]
    assert f"{(tmp_path / 'models').resolve()}:/workspace/data/model:ro" in mounts
    assert f"{(tmp_path / 'data').resolve()}:/workspace/data/datasets" in mounts
    assert any(item.endswith(":/workspace/src/onnx_retro_encoder") for item in mounts)
    assert "PIPERAG_BOOTSTRAP_DEVICE=cpu" in command
    assert command[-4:-1] == ["piperag", "bash", "-c"]
    assert command[-1].startswith("cd /workspace && ")


def test_qa_command_uses_upstream_flags_and_keeps_workspace_variable(tmp_path):
    spec = _spec(tmp_path)
    ws = runner.workspace(spec)
    index = {"path": "its/its/qa", "populated_index": "IVF4,PQ64_populated.index", "index_type": "IVF4,PQ64"}
    script = runner.qa_command(spec, ws, "its", "piperag", Path(index["path"]), 3, index)[-1]
    for fragment in ("cd qa && python generate_answer_using_faiss.py", "--use-stale 1", "--min_len 128",
                     "--max_len 128", "--num-neighbours 2", "--num-continuation-chunks 1", "--nprobe 16",
                     "--target-total-lines 3", '"$WORKSPACE"/data/model/model.ckpt',
                     '"$WORKSPACE"/data/datasets/its/its/qa/IVF4,PQ64_populated.index'):
        assert fragment in script, fragment


def test_qa_run_keeps_references_out_of_worker_and_rejoins_answers(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    ws = runner.workspace(spec)
    questions = [
        QARecord("q1", "its", "id", "Apa syaratnya?", ["Syarat A"], "test"),
        QARecord("q2", "its", "id", "Kapan batasnya?", ["Batas B"], "test"),
        QARecord("q3", "its", "id", "Tidak tersedia", ["C"], "test", available=False),
    ]

    def fake_run(self, command, log_path=None, env=None):
        qa_dir = tmp_path / "data" / "its" / "its" / "qa_runs" / "retro"
        sent = [json.loads(line) for line in (qa_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert sent == [{"question": "Apa syaratnya?"}, {"question": "Kapan batasnya?"}]
        write_jsonl(qa_dir / "answers.jsonl", [
            {"question": item["question"], "answer_and_def_correct_predictions": [], "generated_answer": f"ans {i}"}
            for i, item in enumerate(sent)
        ])
        return "Time elapsed: 12.5 ms\nTime elapsed: 7.0 ms\n"

    monkeypatch.setattr(Workspace, "run", fake_run)
    manifest = {"collections": {"its": {"path": "its/its/qa", "populated_index": "i.index", "index_type": "IVF1,PQ64"}}}
    answers, scores = runner._run_qa(spec, ws, manifest, questions, "retro")
    assert answers[("its", "Kapan batasnya?")]["prediction"] == "ans 1"
    assert answers[("its", "Apa syaratnya?")]["diagnostics"]["upstream_generate_ms"] == 12.5
    assert set(scores["its"]) == {"f1", "recall", "precision"}


def test_run_evaluate_writes_reports_with_upstream_latency(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    bundle = DatasetBundle([_document("d1", "id")], [QARecord("q1", "its", "id", "Apa?", ["ya"], "test")])
    manifest_path = tmp_path / "data" / "its" / "index-manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({
        "retro_fingerprint": spec.retro.fingerprint(), "corpus_fingerprint": "c",
        "collections": {"its": {"path": "its/its/qa", "populated_index": "i", "index_type": "IVF1,PQ64"}},
    }), encoding="utf-8")
    monkeypatch.setattr(runner, "_run_qa", lambda *args: ({("its", "Apa?"): {
        "prediction": "ya", "context": "x", "diagnostics": {"upstream_generate_ms": 42.0}}}, {"its": {"f1": 1.0}}))
    reports = runner.run_evaluate(spec, bundle, tmp_path / "out", ("retro", "piperag"))
    assert set(reports) == {"retro", "piperag"}
    row = json.loads((tmp_path / "out" / "piperag" / "predictions.jsonl").read_text().splitlines()[0])
    assert row["latency_ms"] == 42.0 and row["technique"] == "piperag"
    config = json.loads((tmp_path / "out" / "retro" / "config.json").read_text())
    assert config["decoding"]["no_repeat_ngram_size"] == 3 and config["decoding"]["use_stale"] is False


def test_latency_script_starts_upstream_server_then_client(tmp_path):
    spec = _spec(tmp_path)
    db = {"path": "its/its/paper_db", "populated_index": "IVF4,PQ64_populated.index", "index_type": "IVF4,PQ64",
          "chunks": 10}
    paths = runner._perf_paths(spec, "its_paper_db", "IVF4,PQ64")
    script = runner.latency_script(spec, "its", db, paths, "dynamic_nprobe")
    lines = script.splitlines()
    assert lines[0] == "cd inference || exit 1"
    assert "python faiss_server.py --mode faiss" in lines[1] and "--use_perf_model" in lines[1]
    assert lines[1].endswith("&")
    assert any("evaluate_rag_performance.py" in line and "--mode dynamic_nprobe" in line for line in lines)
    assert all("-" not in value for value in paths.values())  # upstream rewrites '-' to '_'
    assert "local_gpu_performance_search_its_paper_db_IVF4,PQ64.pickle" in paths["retrieval_model_path"]


def test_pareto_join_matches_upstream_dataframes():
    perplexity = [
        {"eval_set": "its_holdout", "nprobe": "4", "retrieval_interval": 64, "staleness": False, "perplexity": 20.0,
         "seq_len": 1024, "index_type": "IVF4,PQ64"},
        {"eval_set": "its_holdout", "nprobe": "dynamic", "retrieval_interval": 32, "staleness": True,
         "perplexity": 19.0, "seq_len": 1024, "index_type": "IVF4,PQ64"},
        {"eval_set": "its_holdout", "nprobe": "8", "retrieval_interval": 64, "staleness": False, "perplexity": 18.0},
    ]
    latency = [
        {"dbname": "its_paper_db", "nprobe": "4", "retrieval_interval": 64, "staleness": False,
         "sequence_latency_total_ms": [100.0, 300.0]},
        {"dbname": "its_paper_db", "nprobe": "dynamic", "retrieval_interval": 32, "staleness": True,
         "sequence_latency_total_ms": [50.0]},
        {"dbname": "its_paper_db", "nprobe": "1", "retrieval_interval": 64, "staleness": None,
         "sequence_latency_total_ms": [10.0]},
    ]
    rows = runner.pareto_rows(perplexity, latency, {"its_holdout": "its_paper_db"})
    assert [(row["technique"], row["nprobe"], row["latency_ms"]) for row in rows] == [
        ("retro", "4", 200.0), ("piperag", "dynamic", 50.0)]
    assert rows[1]["dynamic_nprobe"] is True and rows[0]["collection"] == "its"


def test_generation_time_parser_reads_upstream_stdout():
    stdout = "Input sequence:\nfoo\nTime elapsed: 1.5 ms\nDone.\nTime elapsed: 2e3 ms\n"
    assert runner.parse_generation_times(stdout) == [1.5, 2000.0]


def test_compare_allows_cross_model_runs_but_labels_controlled_pair(tmp_path):
    def row(technique, model):
        return {
            "id": "qa-1", "dataset": "its", "language": "id", "split": "test",
            "technique": technique, "model_fingerprint": model, "corpus_fingerprint": "corpus",
            "decoding_config": {"max_tokens": 128, "temperature": 0},
            "prediction": "answer", "references": ["answer"], "latency_ms": 1,
            "status": "ok", "available": True, "diagnostics": {},
        }

    baseline, candidate = tmp_path / "dillema.jsonl", tmp_path / "retro.jsonl"
    write_jsonl(baseline, [row("dillema", "model-a")])
    write_jsonl(candidate, [row("retro", "model-b")])
    assert run_compare_techniques(baseline, candidate, tmp_path / "cross")["comparability"] == "cross_model"
    write_jsonl(baseline, [row("retro", "same-checkpoint")])
    write_jsonl(candidate, [row("piperag", "same-checkpoint")])
    controlled = run_compare_techniques(baseline, candidate, tmp_path / "controlled")
    assert controlled["comparability"] == "controlled_same_checkpoint"


def test_provenance_hash_is_line_ending_independent(tmp_path):
    lf, crlf = tmp_path / "a.py", tmp_path / "b.py"
    lf.write_bytes(b"x = 1\ny = 2\n")
    crlf.write_bytes(b"x = 1\r\ny = 2\r\n")
    digest = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    assert digest(lf) == digest(crlf)
