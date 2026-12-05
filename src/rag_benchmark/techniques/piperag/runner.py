"""Orchestrate the vendored upstream PipeRAG pipeline (src → qa → inference) on ITS/UniQA.

All model, retrieval, decoding, perplexity and latency computation happens in
the unmodified (or registered-patch) upstream scripts next to this
module (``src/``, ``qa/``, ``inference/``). This module only:

* exports domain documents/questions into upstream input formats,
* invokes upstream scripts with upstream CLI flags,
* joins upstream outputs back to the benchmark's references and reporting.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import re
import shlex
from pathlib import Path
from typing import Any

from ...shared.artifacts import _corpus_fingerprint, _languages, _now
from ...shared.config import collection_name
from ...shared.datasets import dataset_task
from ...shared.evaluation import evaluate_questions
from ...shared.metrics import summarize, write_json, write_jsonl
from ...shared.records import RetrievedEvidence
from .config import UPSTREAM_CHUNK_SIZE, UPSTREAM_CONTINUATION_CHUNKS, UPSTREAM_NUM_NEIGHBOURS, auto_index_type, index_warnings
from .indexing import (
    deterministic_holdout, max_chunks_bound, ordered_documents, populated_index_name, trained_index_name,
    write_documents_jsonl, write_eval_spec, write_index_spec,
)
from .pipeline import RetroPipeline
from .reporting import write_pareto
from .workspace import VENDOR_ROOT, Workspace

LOGGER = logging.getLogger(__name__)
UPSTREAM = {"piperag": "b6eb158", "retro": "6945cdd", "vendored": "src/rag_benchmark/techniques/piperag"}
MODEL_ARGS = ["--retro-config", "$WORKSPACE/data/model/retro.json", "--checkpoint", "$WORKSPACE/data/model/model.ckpt"]
PERPLEXITY_TECHNIQUE = {
    "original": "retro", "no_retrieval": "retro", "one_retrieval": "retro",
    "stale": "piperag", "stale_dynamic_nprobe": "piperag", "stale_without_additional_retrievals": "piperag",
}
LATENCY_TECHNIQUE = {
    "fixed_nprobe": ("retro", "piperag"), "dynamic_nprobe": ("piperag",),
    "RETRO_no_retrieval": ("retro",), "RETRO_one_retrieval": ("retro",),
}
# Top-k chunk ids exported per question for recall@k/MRR/nDCG. The generator itself
# still conditions on UPSTREAM_NUM_NEIGHBOURS (= paper k=2); the first k of this list
# are exactly those neighbours (same index, nprobe, encoder and query chunk).
EXPORT_NEIGHBOURS = 10
TIME_PATTERN = re.compile(r"^Time elapsed: ([0-9.eE+-]+) ms$", re.MULTILINE)


# --------------------------------------------------------------------------- paths

def workspace(spec) -> Workspace:
    return Workspace(
        data_dir=spec.retro.data_dir,
        model_dir=spec.retro.model_dir,
        executor=spec.retro.executor,
        compose_service=spec.retro.compose_service,
        compose_file=VENDOR_ROOT.parents[3] / "docker-compose.yml",
    )


def _dataset_rel(spec) -> Path:
    return Path(spec.dataset)


def _collection_rel(spec, collection: str, track: str) -> Path:
    # Underscores only: upstream rewrites '-' to '_' in some paths.
    return _dataset_rel(spec) / collection / track


def _dbname(spec, collection: str, track: str) -> str:
    return f"{collection}_{track}"


def _manifest_path(spec) -> Path:
    return spec.retro.data_dir / spec.dataset / "index-manifest.json"


def _log(spec, name: str) -> Path:
    return spec.retro.data_dir / spec.dataset / "logs" / f"{name}.log"


def _q(value: str) -> str:
    """Quote a path for a shell while still expanding a leading $WORKSPACE."""

    if value.startswith("$WORKSPACE/"):
        return '"$WORKSPACE"/' + shlex.quote(value[len("$WORKSPACE/"):])
    return shlex.quote(value)


def _ws(rel: Path | str) -> str:
    return f"$WORKSPACE/data/datasets/{Path(rel).as_posix()}"


def _sh(argv: list[str]) -> str:
    return " ".join(_q(str(item)) for item in argv)


# --------------------------------------------------------------------------- index

def _build_index(spec, ws: Workspace, documents, rel: Path, log: Path) -> dict[str, Any]:
    """tokenize_and_chunk → embed_chunks → train_faiss_index → populate_faiss_index (all upstream)."""

    import numpy as np

    host_dir = ws.host_path(rel)
    host_dir.mkdir(parents=True, exist_ok=True)
    document_ids = write_documents_jsonl(host_dir / "docs.jsonl", documents)
    if not document_ids:
        raise ValueError(f"Cannot build an index from an empty corpus: {rel}")
    d = _ws(rel)
    ws.run(ws.shell(" && ".join([
        f"cd src/data",
        _sh(["python", "tokenize_and_chunk.py", f"{d}/docs.jsonl",
             "--chunks-out", f"{d}/chunks.npy", "--seq2chunk-index-out", f"{d}/seq2chunk.npy",
             "--chunk2seq-index-out", f"{d}/chunk2seq.npy",
             "--max-chunks", str(max_chunks_bound(documents, UPSTREAM_CHUNK_SIZE)),
             "--chunk-size", str(UPSTREAM_CHUNK_SIZE)]),
        _sh(["python", "embed_chunks.py", "--input", f"{d}/chunks.npy", "--output", f"{d}/embeddings.npy"]),
    ])), log)
    num_chunks = int(np.load(host_dir / "chunks.npy", mmap_mode="r").shape[0])
    index_type = auto_index_type(num_chunks, spec.retro.pq_m) if spec.retro.index_type == "auto" else spec.retro.index_type
    warnings = index_warnings(num_chunks, index_type)
    for message in warnings:
        LOGGER.warning("%s: %s", rel, message)
    write_index_spec(host_dir)
    ws.run(ws.shell(" && ".join([
        "cd src/data",
        _sh(["python", "train_faiss_index.py", "--spec", f"{d}/index.spec.json", "--index-type", index_type,
             "--max-training-vectors", str(num_chunks),
             "--output", f"{d}/{trained_index_name(index_type)}"]),
        _sh(["python", "populate_faiss_index.py", "--spec", f"{d}/index.spec.json",
             "--trained-index", f"{d}/{trained_index_name(index_type)}",
             "--output-index", f"{d}/{populated_index_name(index_type)}"]),
    ])), log)
    return {
        "path": rel.as_posix(), "documents": len(document_ids), "chunks": num_chunks,
        "index_type": index_type, "populated_index": populated_index_name(index_type),
        "warnings": warnings,
    }


def _tokenize_only(ws: Workspace, documents, rel: Path, log: Path) -> dict[str, Any]:
    import numpy as np

    host_dir = ws.host_path(rel)
    host_dir.mkdir(parents=True, exist_ok=True)
    ids = write_documents_jsonl(host_dir / "docs.jsonl", documents)
    d = _ws(rel)
    ws.run(ws.shell("cd src/data && " + _sh([
        "python", "tokenize_and_chunk.py", f"{d}/docs.jsonl",
        "--chunks-out", f"{d}/chunks.npy", "--seq2chunk-index-out", f"{d}/seq2chunk.npy",
        "--chunk2seq-index-out", f"{d}/chunk2seq.npy",
        "--max-chunks", str(max_chunks_bound(documents, UPSTREAM_CHUNK_SIZE)),
        "--chunk-size", str(UPSTREAM_CHUNK_SIZE),
    ])), log)
    return {"path": rel.as_posix(), "documents": len(ids),
            "chunks": int(np.load(host_dir / "chunks.npy", mmap_mode="r").shape[0])}


def run_index(spec, bundle) -> dict[str, Any]:
    ws = workspace(spec)
    ws.ensure_host_dirs()
    log = _log(spec, "index")
    corpus_fingerprint = _corpus_fingerprint(bundle.documents)
    lm_task = dataset_task(spec.dataset) == "lm"
    if lm_task:
        # Raw-text corpora: db.jsonl is the database and eval.jsonl the perplexity set (no QA index).
        paper_train, paper_holdout = list(bundle.documents), list(bundle.eval_documents)
    else:
        paper_train, paper_holdout = deterministic_holdout(bundle.documents, spec.paper.holdout_fraction, spec.paper.seed)
    collections: dict[str, Any] = {}
    paper_collections: dict[str, Any] = {}
    for language in _languages(spec.dataset):
        name = collection_name(spec.dataset, language)
        documents = [item for item in bundle.documents if item.language == language]
        if not lm_task:
            collections[name] = _build_index(spec, ws, documents, _collection_rel(spec, name, "qa"), log)
        if spec.paper.enabled or lm_task:
            train = [item for item in paper_train if item.language == language]
            holdout = [item for item in paper_holdout if item.language == language]
            db = _build_index(spec, ws, train, _collection_rel(spec, name, "paper_db"), log)
            val_rel = _collection_rel(spec, name, "paper_val")
            val = _tokenize_only(ws, holdout, val_rel, log)
            write_eval_spec(
                ws.host_path(val_rel), ws.host_path(_collection_rel(spec, name, "paper_db")),
                eval_set=f"{name}_holdout", dbname=_dbname(spec, name, "paper_db"), index_type=db["index_type"],
            )
            paper_collections[name] = {"db": db, "val": {**val, "spec": f"{val_rel.as_posix()}/val.spec.json"},
                                       "holdout_ids": [item.id for item in holdout]}
    manifest = {
        "schema_version": 4,
        "created_at": _now(),
        "dataset": spec.dataset,
        "corpus_fingerprint": corpus_fingerprint,
        "retro_fingerprint": spec.retro.fingerprint(),
        "upstream": UPSTREAM,
        "collections": collections,
        "paper_collections": paper_collections,
        "paper_split": {
            "mode": "db_eval_files" if lm_task else "deterministic_holdout",
            "seed": spec.paper.seed, "holdout_fraction": None if lm_task else spec.paper.holdout_fraction,
            "train_documents": len(paper_train), "holdout_documents": len(paper_holdout),
        },
    }
    write_json(_manifest_path(spec), manifest)
    return manifest


def _load_manifest(spec) -> dict[str, Any]:
    path = _manifest_path(spec)
    if not path.is_file():
        raise FileNotFoundError(f"PipeRAG index manifest not found: {path}. Run --stage index first.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("retro_fingerprint") != spec.retro.fingerprint():
        raise ValueError("PipeRAG indexes were built with a different index configuration; re-run --stage index")
    return value


# --------------------------------------------------------------------------- QA (qa/)

def parse_generation_times(stdout: str) -> list[float]:
    return [float(item) for item in TIME_PATTERN.findall(stdout)]


def qa_command(spec, ws: Workspace, collection: str, variant: str, rel: Path, count: int, index: dict) -> list[str]:
    qa_rel = _dataset_rel(spec) / collection / "qa_runs" / variant
    argv = [
        "python", "generate_answer_using_faiss.py", *MODEL_ARGS,
        "--num-neighbours", str(UPSTREAM_NUM_NEIGHBOURS),
        "--num-continuation-chunks", str(UPSTREAM_CONTINUATION_CHUNKS),
        "--index_dir", f"{_ws(rel)}/{index['populated_index']}",
        "--spec_file", f"{_ws(rel)}/index.spec.json",
        "--min_len", str(spec.retro.total_length),
        "--max_len", str(spec.retro.total_length),
        "--use-stale", "1" if variant == "piperag" else "0",
        "--export-neighbours", str(EXPORT_NEIGHBOURS),
        "--nprobe", str(spec.retro.nprobe),
        "--target-total-lines", str(count),
        "--input-file", f"{_ws(qa_rel)}/questions.jsonl",
        "--out-file", f"{_ws(qa_rel)}/answers.jsonl",
    ]
    if spec.retro.omp_threads is not None:
        argv += ["--omp_threads", str(spec.retro.omp_threads)]
    return ws.shell("cd qa && " + _sh(argv))


def _chunk_document_map(host_index_dir: Path, documents) -> tuple[Any, list]:
    """Upstream ``chunk2seq.npy`` plus the documents in sequence order, checked against ``docs.jsonl``."""

    import numpy as np

    ordered = ordered_documents(documents)
    lines = [json.loads(line)["text"] for line in
             (host_index_dir / "docs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(ordered) or any(text != doc.text for text, doc in zip(lines, ordered)):
        raise ValueError(
            f"{host_index_dir}/docs.jsonl does not match the current corpus; re-run --stage index"
        )
    return np.load(host_index_dir / "chunk2seq.npy", mmap_mode="r"), ordered


def _evidence_from_chunks(row: dict, chunk2seq, ordered) -> list[RetrievedEvidence]:
    evidence: list[RetrievedEvidence] = []
    ids = row.get("retrieved_chunk_ids") or []
    distances = row.get("retrieved_distances") or [None] * len(ids)
    for rank, (chunk_id, distance) in enumerate(zip(ids, distances), 1):
        chunk_id = int(chunk_id)
        if chunk_id < 0 or chunk_id >= len(chunk2seq):
            continue
        document = ordered[int(chunk2seq[chunk_id])]
        evidence.append(RetrievedEvidence(
            source_id=document.id,
            chunk_id=str(chunk_id),
            text="",
            rerank_score=-float(distance) if distance is not None else 0.0,
            metadata={
                "source_path": document.source_path,
                "aliases": list(document.aliases),
                "faiss_distance": distance,
                "used_by_generator": rank <= UPSTREAM_NUM_NEIGHBOURS,
            },
        ))
    return evidence


def _run_qa(spec, ws: Workspace, manifest: dict, questions, variant: str, documents=None) -> tuple[dict, dict]:
    answers: dict[tuple[str, str], dict[str, Any]] = {}
    upstream_scores: dict[str, Any] = {}
    for collection, index in manifest["collections"].items():
        group = [item for item in questions if item.available and collection_name(spec.dataset, item.language) == collection]
        if not group:
            continue
        unique = list(dict.fromkeys(item.question for item in group))
        qa_rel = _dataset_rel(spec) / collection / "qa_runs" / variant
        host_dir = ws.host_path(qa_rel)
        host_dir.mkdir(parents=True, exist_ok=True)
        # References never enter the worker input (AI_CONTEXT rule); rejoined below.
        write_jsonl(host_dir / "questions.jsonl", [{"question": text} for text in unique])
        stdout = ws.run(qa_command(spec, ws, collection, variant, Path(index["path"]), len(unique), index),
                        _log(spec, f"qa_{collection}_{variant}"))
        rows = [json.loads(line) for line in (host_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != len(unique):
            raise RuntimeError(f"Upstream wrote {len(rows)} answers for {len(unique)} questions ({collection}/{variant})")
        times = parse_generation_times(stdout)
        chunk_map = None
        if documents is not None:
            # Same selection as run_index: the collection's indexed languages only.
            languages = {language for language in _languages(spec.dataset)
                         if collection_name(spec.dataset, language) == collection}
            collection_documents = [item for item in documents if item.language in languages]
            chunk_map = _chunk_document_map(ws.host_path(Path(index["path"])), collection_documents)
        for position, (text, row) in enumerate(zip(unique, rows)):
            if row.get("question") != text:
                raise RuntimeError(f"Upstream answer order mismatch at line {position} ({collection}/{variant})")
            answers[(collection, text)] = {
                "prediction": str(row.get("generated_answer") or ""),
                "context": "[neighbours retrieved inside upstream RETRO generate(); chunk ids exported]",
                "evidence": _evidence_from_chunks(row, *chunk_map) if chunk_map else [],
                "diagnostics": {
                    "generator_neighbours": UPSTREAM_NUM_NEIGHBOURS,
                    "exported_neighbours": len(row.get("retrieved_chunk_ids") or []),
                    "engine": "upstream qa/generate_answer_using_faiss.py",
                    "upstream_generate_ms": times[position] if position < len(times) else None,
                    "use_stale": variant == "piperag",
                    "total_length": spec.retro.total_length,
                    "nprobe": spec.retro.nprobe,
                    "index_type": index["index_type"],
                },
            }
        upstream_scores[collection] = _upstream_na_quality(host_dir, group, answers, collection)
    return answers, upstream_scores


def _upstream_na_quality(host_dir: Path, group, answers, collection: str) -> dict[str, float]:
    """Score with the vendored ``qa/eval_na_quality.py`` (max F1/recall/precision over references)."""

    import subprocess
    import sys

    scored = host_dir / "answers_with_references.jsonl"
    write_jsonl(scored, [{
        "question": item.question,
        "answer_and_def_correct_predictions": list(item.references),
        "generated_answer": answers[(collection, item.question)]["prediction"],
    } for item in group if item.references])
    if not scored.read_text(encoding="utf-8").strip():
        return {}
    completed = subprocess.run(
        [sys.executable, "eval_na_quality.py", "--fname", str(scored)],
        cwd=VENDOR_ROOT / "qa", capture_output=True, text=True, encoding="utf-8", check=True,
    )
    result = {}
    for key in ("F1", "Recall", "Precision"):
        match = re.search(rf"^Average {key}: ([0-9.eE+-]+)$", completed.stdout, re.MULTILINE)
        if match:
            result[key.casefold()] = float(match.group(1))
    return result


def _pipeline(variant: str, answers):
    from ..piperag.pipeline import PipeRagPipeline

    return (PipeRagPipeline if variant == "piperag" else RetroPipeline)(answers)


def _write_technique_output(output: Path, rows: list[dict], config: dict[str, Any]) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "predictions.jsonl", rows)
    summary = summarize(rows)
    summary["upstream_na_quality"] = config.get("upstream_na_quality")
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", {
        "schema_version": 4,
        "created_at": _now(),
        "technique": config["technique"],
        "dataset": config["dataset"],
        "prediction_records": len(rows),
        "python": platform.python_version(),
        "upstream": UPSTREAM,
        "files": ["manifest.json", "predictions.jsonl", "metrics.json", "config.json"],
    })
    return summary


def model_hashes(model_dir: Path) -> dict[str, str | None]:
    """SHA-256 of the checkpoint and config actually mounted into the upstream workspace."""

    import hashlib

    result: dict[str, str | None] = {}
    for name in ("model.ckpt", "retro.json"):
        path = model_dir / name
        if not path.is_file():
            result[name] = None
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def run_evaluate(spec, bundle, output: Path, variants: tuple[str, ...]) -> dict[str, dict]:
    manifest = _load_manifest(spec)
    ws = workspace(spec)
    questions = bundle.questions_for_split(spec.evaluation_split)
    hashes = model_hashes(spec.retro.model_dir)
    reports: dict[str, dict] = {}
    for variant in variants:
        answers, upstream_scores = _run_qa(spec, ws, manifest, questions, variant, bundle.documents)
        decoding = {
            "engine": "upstream RetroModelLMHeadLightning.generate", "do_sample": False, "num_beams": 1,
            "no_repeat_ngram_size": 3, "min_length": spec.retro.total_length,
            "max_length": spec.retro.total_length, "use_stale": variant == "piperag",
        }
        records = evaluate_questions(
            questions, _pipeline(variant, answers), spec.dataset, variant,
            f"piperag@{UPSTREAM['piperag']}", manifest["corpus_fingerprint"], decoding,
        )
        for record in records:
            upstream_ms = record.diagnostics.get("upstream_generate_ms")
            if upstream_ms is not None:
                record.latency_ms = round(float(upstream_ms), 3)
        reports[variant] = _write_technique_output(output / variant, [item.to_dict() for item in records], {
            "technique": variant,
            "dataset": spec.dataset,
            "corpus_fingerprint": manifest["corpus_fingerprint"],
            "decoding": decoding,
            "retro": spec.retro.public_dict(),
            "piperag": spec.piperag.public_dict() if spec.piperag else None,
            "indexes": manifest["collections"],
            "model_sha256": hashes,
            "upstream_na_quality": upstream_scores,
        })
    return reports


# --------------------------------------------------------------------------- paper (src/ + inference/)

def _perf_paths(spec, dbname: str, index_type: str) -> dict[str, str]:
    server = spec.paper.server_name
    root = "$WORKSPACE/inference/performance"
    return {
        "generation_model_path": f"{root}/{server}_performance_generation_len_1024_k_2.pickle",
        "retrieval_model_path": f"{root}/{server}_performance_search_{dbname}_{index_type}.pickle",
        "sbert_model_path": f"{root}/{server}_performance_SBERT.pickle",
    }


def _ensure_onnx(spec, ws: Workspace, log: Path) -> None:
    encoder = ws.data_dir / "_onnx" / "encoder" / "retro_encoder.onnx"
    decoder = ws.data_dir / "_onnx" / "decoder" / "retro_decoder.onnx"
    if encoder.is_file() and decoder.is_file():
        return
    ws.run(ws.shell("cd src && " + _sh([
        "python", "generate_retro_onnx.py", *MODEL_ARGS, "--prompt", spec.paper.onnx_prompt,
        "--num-neighbours", str(UPSTREAM_NUM_NEIGHBOURS),
        "--num-continuation-chunks", str(UPSTREAM_CONTINUATION_CHUNKS),
        "--need-export", "1", "--run-with-binding", "1",
    ])), log)


def _profile(spec, ws: Workspace, collection: str, db: dict, log: Path) -> dict[str, str]:
    """Upstream performance profiling: SBERT, FAISS search (linear regression), ONNX generation."""

    dbname = _dbname(spec, collection, "paper_db")
    paths = _perf_paths(spec, dbname, db["index_type"])
    db_ws = _ws(db["path"])
    steps = ["cd inference"]
    if not (ws.performance_host_dir() / Path(paths["sbert_model_path"]).name).is_file():
        steps.append(_sh(["python", "test_sbert_performance.py", "--nq", str(spec.paper.sbert_nq),
                          "--chunk_size", str(UPSTREAM_CHUNK_SIZE), "--perf_file", paths["sbert_model_path"]]))
    steps.append(_sh(["python", "test_retrieval_performance.py",
                      "--index_dir", f"{db_ws}/{db['populated_index']}",
                      "--query_file", f"{db_ws}/embeddings.npy",
                      "--nq", str(min(spec.paper.query_embeddings_nq, int(db["chunks"]))),
                      "--max_nprobe", str(spec.paper.max_profile_nprobe),
                      "--save_perf", "--perf_file", paths["retrieval_model_path"]]))
    if not (ws.performance_host_dir() / Path(paths["generation_model_path"]).name).is_file():
        steps.append(_sh(["python", "inference_client.py", "--mode", "profile_local_generation",
                          "--checkpoint", "$WORKSPACE/data/model/model.ckpt",
                          "--retro_config", "$WORKSPACE/data/model/retro.json",
                          "--batch_size", "1", "--chunk_size", str(UPSTREAM_CHUNK_SIZE),
                          "--num_continuation_chunks", str(UPSTREAM_CONTINUATION_CHUNKS),
                          "--num_neighbours", str(UPSTREAM_NUM_NEIGHBOURS),
                          "--interval", "64", "--max_seq_len", "1024",
                          "--num_runs", str(spec.paper.profile_runs),
                          "--perf_file", paths["generation_model_path"]]))
    ws.run(ws.shell(" && ".join(steps), env=_gpu_env(spec)), log, env=_gpu_env(spec))
    return paths


def _gpu_env(spec) -> dict[str, str]:
    env = {"PIPERAG_BOOTSTRAP_DEVICE": "cpu"}
    if spec.paper.max_eval_batch_size is not None:
        env["PIPERAG_MAX_EVAL_BATCH_SIZE"] = str(spec.paper.max_eval_batch_size)
    return env


def _perplexity(spec, ws: Workspace, collection: str, entry: dict, paths: dict, modes: list[str], log: Path) -> None:
    out = f"$WORKSPACE/plots/{spec.dataset}_perplexity_df.pickle"
    steps = ["cd src"]
    for mode in modes:
        argv = ["python", "evaluation_perplexity_all.py", "--test_dataset_spec", _ws(entry["val"]["spec"]),
                "--mode", mode, "--out_df_path", out]
        if mode == "stale_dynamic_nprobe":
            argv += ["--perf_model_server_inference", spec.paper.server_name,
                     "--perf_model_server_retrieval", spec.paper.server_name]
            for key, value in paths.items():
                argv += [f"--{key}", value]
            argv += spec.piperag.cli_args() if spec.piperag else []
        steps.append(_sh(argv))
    ws.run(ws.shell(" && ".join(steps), env=_gpu_env(spec)), log, env=_gpu_env(spec))


def latency_script(spec, collection: str, db: dict, paths: dict, mode: str) -> str:
    """faiss_server.py in the background + evaluate_rag_performance.py, as in upstream inference/README."""

    dbname = _dbname(spec, collection, "paper_db")
    db_ws = _ws(db["path"])
    server = ["python", "faiss_server.py", "--mode", "faiss", "--host", "127.0.0.1", "--port", "50051",
              "--index_dir", f"{db_ws}/{db['populated_index']}", "--spec_file", f"{db_ws}/index.spec.json",
              "--nprobe", str(spec.retro.nprobe)]
    if spec.retro.omp_threads is not None:
        server += ["--omp_threads", str(spec.retro.omp_threads)]
    if mode == "dynamic_nprobe":
        server += ["--use_perf_model"]
        for key, value in paths.items():
            server += [f"--{key}", value]
        server += spec.piperag.cli_args() if spec.piperag else []
    client = ["python", "evaluate_rag_performance.py", "--host", "127.0.0.1", "--port", "50051",
              "--checkpoint", "$WORKSPACE/data/model/model.ckpt", "--retro_config", "$WORKSPACE/data/model/retro.json",
              "--encoder_dir", "../src/onnx_retro_encoder/retro_encoder.onnx",
              "--decoder_dir", "../src/onnx_retro_decoder/retro_decoder.onnx",
              "--mode", mode, "--dbname", dbname, "--index_type", db["index_type"],
              "--server_inference", spec.paper.server_name, "--server_retrieval", spec.paper.server_name,
              "--out_df_path", f"$WORKSPACE/plots/{spec.dataset}_latency_df.pickle",
              "--num_runs", str(spec.paper.latency_runs)]
    return "\n".join([
        "cd inference || exit 1",
        f"{_sh(server)} > /tmp/faiss_server.log 2>&1 &",
        "SERVER=$!",
        "for i in $(seq 1 900); do",
        "  kill -0 $SERVER 2>/dev/null || { tail -n 40 /tmp/faiss_server.log; exit 1; }",
        "  python -c \"import socket; socket.create_connection(('127.0.0.1', 50051), 1)\" 2>/dev/null && break",
        "  sleep 1",
        "done",
        _sh(client),
        "status=$?",
        "kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null",
        "tail -n 20 /tmp/faiss_server.log",
        "exit $status",
    ])


EXPORT_DF = (
    "python -c \"import json, sys, pandas as pd, numpy as np; "
    "df = pd.read_pickle(sys.argv[1]); "
    "conv = lambda v: [conv(x) for x in v] if isinstance(v, (list, tuple, np.ndarray)) else (v.item() if hasattr(v, 'item') else v); "
    "json.dump([{k: conv(v) for k, v in row.items()} for row in df.to_dict('records')], open(sys.argv[2], 'w'))\" "
)


def _export_df(ws: Workspace, name: str, log: Path) -> list[dict[str, Any]]:
    pickle = ws.plots_host_dir() / f"{name}.pickle"
    if not pickle.is_file():
        return []
    ws.run(ws.shell(EXPORT_DF + _sh([f"$WORKSPACE/plots/{name}.pickle", f"$WORKSPACE/plots/{name}.json"])), log)
    return json.loads((ws.plots_host_dir() / f"{name}.json").read_text(encoding="utf-8"))


def pareto_rows(perplexity: list[dict], latency: list[dict], dbname_by_eval_set: dict[str, str]) -> list[dict[str, Any]]:
    """Join upstream perplexity and latency DataFrames on (index, nprobe, interval, staleness)."""

    def latency_key(row):
        return (row.get("dbname"), str(row.get("nprobe")), int(row.get("retrieval_interval") or 0), bool(row.get("staleness")))

    by_key: dict[tuple, dict] = {}
    for row in latency:
        if row.get("staleness") is None:
            continue
        by_key[latency_key(row)] = row
    rows = []
    for row in perplexity:
        dbname = dbname_by_eval_set.get(row.get("eval_set"))
        key = (dbname, str(row.get("nprobe")), int(row.get("retrieval_interval") or 0), bool(row.get("staleness")))
        match = by_key.get(key)
        if match is None:
            continue
        totals = [float(value) for value in match.get("sequence_latency_total_ms") or []]
        per_token = [float(value) for run in match.get("sequence_latency_per_token_ms") or []
                     for value in (run if isinstance(run, (list, tuple)) else [run])]
        rows.append({
            "technique": "piperag" if row.get("staleness") else "retro",
            "collection": str(row.get("eval_set") or "").removesuffix("_holdout"),
            "retrieval_interval": key[2],
            "nprobe": key[1],
            "dynamic_nprobe": key[1] == "dynamic",
            "perplexity": float(row.get("perplexity")),
            "latency_ms": sum(totals) / len(totals) if totals else None,
            "latency_measurements_ms": totals,
            "latency_per_token_ms": sum(per_token) / len(per_token) if per_token else None,
            "seq_len": row.get("seq_len"),
            "index_type": row.get("index_type"),
        })
    return [item for item in rows if item["latency_ms"] is not None]


def _mean(values) -> float | None:
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def lm_reports(spec, perplexity: list[dict], paper_collections: dict, bundle, variants,
               pareto: list[dict] | None = None) -> dict[str, dict]:
    """Per-technique perplexity summary for task: lm (RETRO = staleness False, PipeRAG = True).

    ``pareto`` rows from :func:`pareto_rows` add the upstream generation latency to each
    grid row with the same (technique, collection, nprobe, retrieval interval).
    """

    timing = {(row["technique"], row["collection"], str(row["nprobe"]), int(row["retrieval_interval"])): row
              for row in pareto or []}

    eval_sets = {f"{name}_holdout" for name in paper_collections}
    scored_bytes = sum(len(item.text.encode("utf-8")) for item in bundle.eval_documents)
    val_tokens = sum(int(entry["val"]["chunks"]) * UPSTREAM_CHUNK_SIZE for entry in paper_collections.values())
    reports = {}
    for variant in variants:
        rows = [row for row in perplexity if row.get("eval_set") in eval_sets
                and bool(row.get("staleness")) == (variant == "piperag") and row.get("perplexity") is not None]
        rows = [{key: row.get(key) for key in ("eval_set", "dbname", "index_type", "seq_len", "nprobe",
                                                "retrieval_interval", "staleness", "perplexity")} for row in rows]
        for row in rows:
            match = timing.get((variant, str(row["eval_set"]).removesuffix("_holdout"), str(row["nprobe"]),
                                int(row.get("retrieval_interval") or 0)), {})
            row["latency_ms"] = match.get("latency_ms")
            row["latency_per_token_ms"] = match.get("latency_per_token_ms")
        headline = next((row for row in rows if str(row["nprobe"]) == str(spec.retro.nprobe)
                         and int(row.get("retrieval_interval") or 0) == 64), None)
        best = min(rows, key=lambda row: float(row["perplexity"]), default=None)

        def bpb(row):
            if not row or not scored_bytes:
                return None
            return math.log2(float(row["perplexity"])) * val_tokens / scored_bytes

        reports[variant] = {
            "dataset": spec.dataset, "task": "lm", "technique": variant,
            "headline": {**headline, "bits_per_byte_estimate": bpb(headline)} if headline else None,
            "best": {**best, "bits_per_byte_estimate": bpb(best)} if best else None,
            "grid": rows,
            "latency_ms_mean": _mean([row["latency_ms"] for row in rows]),
            "latency_per_token_ms_mean": _mean([row["latency_per_token_ms"] for row in rows]),
            "notes": "perplexity is per T5 token from upstream evaluation_perplexity_all.py; "
                     "bits_per_byte_estimate uses padded 64-token val chunks and is an upper-bound estimate; "
                     "latency_ms is the mean upstream time to generate one seq_len-token sequence "
                     "(generation plus retrieval every retrieval_interval tokens, evaluate_rag_performance.py); "
                     "latency_ms_mean averages the grid rows that have a latency measurement",
        }
    return reports


def run_paper_evaluation(spec, bundle, output: Path, variants: tuple[str, ...]) -> list[dict[str, Any]]:
    lm_task = dataset_task(spec.dataset) == "lm"
    if (not spec.paper.enabled and not lm_task) or not variants:
        return []
    manifest = _load_manifest(spec)
    paper_collections = dict(manifest.get("paper_collections") or {})
    if not paper_collections:
        raise ValueError("Paper indexes are missing from the manifest; re-run with --stage index or --stage all.")
    ws = workspace(spec)
    ws.ensure_host_dirs()
    log = _log(spec, "paper")
    perplexity_modes = [mode for mode in spec.paper.perplexity_modes if PERPLEXITY_TECHNIQUE[mode] in variants]
    latency_modes = [mode for mode in spec.paper.latency_modes if set(LATENCY_TECHNIQUE[mode]) & set(variants)]
    needs_profile = "stale_dynamic_nprobe" in perplexity_modes or "dynamic_nprobe" in latency_modes
    if latency_modes or needs_profile:
        _ensure_onnx(spec, ws, log)
    profiles: dict[str, Any] = {}
    for collection, entry in sorted(paper_collections.items()):
        db = entry["db"]
        paths = _profile(spec, ws, collection, db, log) if needs_profile else _perf_paths(
            spec, _dbname(spec, collection, "paper_db"), db["index_type"])
        profiles[collection] = paths
        if perplexity_modes:
            _perplexity(spec, ws, collection, entry, paths, perplexity_modes, log)
        for mode in latency_modes:
            ws.run(ws.shell(latency_script(spec, collection, db, paths, mode), env=_gpu_env(spec)), log, env=_gpu_env(spec))
    perplexity = _export_df(ws, f"{spec.dataset}_perplexity_df", log)
    latency = _export_df(ws, f"{spec.dataset}_latency_df", log)
    dbname_by_eval_set = {f"{name}_holdout": _dbname(spec, name, "paper_db") for name in paper_collections}
    rows = pareto_rows(perplexity, latency, dbname_by_eval_set)
    write_pareto(output / "paper", rows)
    write_json(output / "paper" / "perplexity_upstream.json", perplexity)
    write_json(output / "paper" / "latency_upstream.json", latency)
    write_json(output / "paper" / "profile.json", profiles)
    if lm_task:
        for variant, report in lm_reports(spec, perplexity, paper_collections, bundle, variants, rows).items():
            (output / variant).mkdir(parents=True, exist_ok=True)
            write_json(output / variant / "metrics.json", report)
    return rows


# --------------------------------------------------------------------------- doctor

DOCTOR_SCRIPT = (
    "python -c \"import json, torch, transformers, pytorch_lightning, onnxruntime, faiss, sentence_transformers; "
    "cuda = torch.cuda.is_available(); "
    "cap = torch.cuda.get_device_capability(0) if cuda else None; "
    "print(json.dumps({'cuda': cuda, 'device': torch.cuda.get_device_name(0) if cuda else None, "
    "'capability': cap, 'torch_arch_list': torch.cuda.get_arch_list(), 'torch': torch.__version__, "
    "'transformers': transformers.__version__, 'pytorch_lightning': pytorch_lightning.__version__, "
    "'onnxruntime': onnxruntime.__version__, 'onnx_providers': onnxruntime.get_available_providers(), "
    "'faiss': faiss.__version__, 'sentence_transformers': sentence_transformers.__version__}))\""
)


def doctor(spec) -> dict[str, Any]:
    ws = workspace(spec)
    assets = {name: (spec.retro.model_dir / name).is_file() for name in ("model.ckpt", "retro.json")}
    expected = {
        name: record["vendored_sha256"]
        for name, record in json.loads((VENDOR_ROOT / "PROVENANCE.json").read_text())["files"].items()
    }
    source_check = (
        "import hashlib, json; from pathlib import Path; "
        f"expected = {expected!r}; "
        "bad = [name for name, digest in expected.items() "
        "if not Path(name).is_file() or "
        "hashlib.sha256(Path(name).read_bytes().replace(b'\\r\\n', b'\\n')).hexdigest() != digest]; "
        "print(json.dumps(bad))"
    )
    image_mismatched = json.loads(ws.run(ws.shell("python -c " + shlex.quote(source_check))).strip().splitlines()[-1])
    stdout = ws.run(ws.shell(DOCTOR_SCRIPT))
    environment = json.loads(stdout.strip().splitlines()[-1])
    problems = [f"missing {name} in {spec.retro.model_dir}" for name, ok in assets.items() if not ok]
    if image_mismatched:
        problems.append(
            f"PipeRAG image sources differ from PROVENANCE.json: {image_mismatched}; "
            "rebuild with docker compose build piperag"
        )
    if not environment.get("cuda"):
        problems.append("CUDA is unavailable inside the piperag container")
    capability = environment.get("capability")
    if capability:
        arch = f"sm_{capability[0]}{capability[1]}"
        if arch not in (environment.get("torch_arch_list") or []):
            problems.append(f"torch wheel does not support {arch}")
    if "CUDAExecutionProvider" not in (environment.get("onnx_providers") or []):
        problems.append("onnxruntime CUDAExecutionProvider is unavailable")
    if not str(environment.get("transformers", "")).startswith("4.21"):
        problems.append("transformers must be 4.21.x (upstream pin) for transformers.generation_utils")
    index = {"status": "not_built"}
    if _manifest_path(spec).is_file():
        manifest = _load_manifest(spec)
        entries = list(manifest["collections"].values()) + [
            item["db"] for item in (manifest.get("paper_collections") or {}).values()]
        missing = [entry["path"] for entry in entries
                   if not (ws.host_path(entry["path"]) / entry["populated_index"]).is_file()]
        index = {"status": "ok" if not missing else "missing_files", "missing": missing}
    provenance = verify_vendor()
    if provenance["mismatched"]:
        problems.append(f"vendored upstream files differ from PROVENANCE.json: {provenance['mismatched']}")
    return {
        "status": "ok" if not problems else "error",
        "problems": problems,
        "environment": environment,
        "assets": assets,
        "index_validation": index,
        "vendor": provenance,
        "image_vendor_mismatched": image_mismatched,
    }


def verify_vendor(root: Path = VENDOR_ROOT) -> dict[str, Any]:
    import hashlib

    manifest = json.loads((root / "PROVENANCE.json").read_text(encoding="utf-8"))
    mismatched, missing = [], []
    for rel, value in manifest["files"].items():
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != value["vendored_sha256"]:
            mismatched.append(rel)
    patched = sorted(rel for rel, value in manifest["files"].items() if value["patches"])
    return {"commit": manifest["commit"], "files": len(manifest["files"]), "patched": patched,
            "mismatched": mismatched + missing}
