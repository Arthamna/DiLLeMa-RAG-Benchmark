"""Index, QA and perplexity runs for the modern PipeRAG port with naive/late chunk embeddings.

Everything runs in-process on the host environment (transformers>=4.43); no Docker
and no vendored script is involved. Output files follow the vendored runner
(``predictions.jsonl``, ``metrics.json``, ``config.json``, ``manifest.json`` per
technique, plus ``leaderboard.csv``) so the existing comparison tools read them.

Directory layout under ``experiment.data_dir``::

    {collection}/{track}/tokens/          docs.jsonl + chunks.npy/seq2chunk.npy/chunk2seq.npy (shared)
    {collection}/{track}/{variant}/       chunk files + embeddings.npy + index.spec.json + FAISS index
    {collection}/paper_val/{variant}/     holdout chunks + val.spec.json → ../../paper_db/{variant}

``track`` is ``qa`` (whole corpus, used for QA) or ``paper_db`` (corpus minus the
perplexity holdout).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...shared.artifacts import _corpus_fingerprint, _languages, _now
from ...shared.config import collection_name
from ...shared.evaluation import evaluate_questions
from ...shared.metrics import summarize, write_json, write_jsonl
from ...shared.records import RetrievedEvidence
from ..piperag.config import auto_index_type, index_warnings
from ..piperag.indexing import (
    CHUNK_FILES, deterministic_holdout, ordered_documents, populated_index_name, trained_index_name,
    write_documents_jsonl, write_eval_spec, write_index_spec,
)
from .config import CHUNK_SIZE, CONTINUATION_CHUNKS, NUM_NEIGHBOURS, ExperimentConfig, Variant
from .encoders import load_encoder
from .late_chunking.embedder import embed_chunks
from .piperag_modern.chunking import get_tokenizer, read_docs_jsonl, tokenize_and_chunk
from .piperag_modern.faiss_index import populate_index, train_index
from .pipeline import ReplayPipeline

LOGGER = logging.getLogger(__name__)
SCHEMA = 1
ENGINE = "experiment.piperag_modern (transformers>=4.43 port of piperag@b6eb158)"


# --------------------------------------------------------------------------- helpers

def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _manifest_path(cfg: ExperimentConfig) -> Path:
    return cfg.data_dir / "index-manifest.json"


def _load_manifest(cfg: ExperimentConfig) -> dict[str, Any]:
    path = _manifest_path(cfg)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": SCHEMA, "entries": {}}


def _collections(cfg: ExperimentConfig, documents) -> dict[str, list]:
    result = {}
    for language in _languages(cfg.dataset):
        result[collection_name(cfg.dataset, language)] = [item for item in documents if item.language == language]
    return result


# --------------------------------------------------------------------------- index

def _tokens(cfg: ExperimentConfig, collection: str, track: str, documents, t5) -> dict[str, Any]:
    tokens_dir = cfg.data_dir / collection / track / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _corpus_fingerprint(documents)
    meta_path = tokens_dir / "tokens.json"
    if meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint \
            and all((tokens_dir / name).is_file() for name in CHUNK_FILES.values()):
        return json.loads(meta_path.read_text(encoding="utf-8"))
    ids = write_documents_jsonl(tokens_dir / "docs.jsonl", documents)
    if not ids:
        raise ValueError(f"empty corpus for {collection}/{track}")
    counts = tokenize_and_chunk(read_docs_jsonl(tokens_dir / "docs.jsonl"), tokens_dir, CHUNK_SIZE, t5)
    meta = {"fingerprint": fingerprint, "document_ids": ids, **counts}
    write_json(meta_path, meta)
    return meta


def _variant_index(cfg: ExperimentConfig, collection: str, track: str, variant: Variant, t5, entries: dict,
                   force: bool = False) -> dict[str, Any]:
    tokens_dir = cfg.data_dir / collection / track / "tokens"
    out = cfg.data_dir / collection / track / variant.name
    key = f"{collection}/{track}/{variant.name}"
    tokens_meta = json.loads((tokens_dir / "tokens.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(json.dumps({
        "corpus": tokens_meta["fingerprint"], "variant": variant.fingerprint(),
        "index_type": cfg.index_type, "pq_m": cfg.pq_m,
    }, sort_keys=True).encode()).hexdigest()
    previous = entries.get(key)
    if not force and previous and previous.get("fingerprint") == fingerprint \
            and (out / previous.get("populated_index", "-")).is_file():
        LOGGER.info("%s: index up to date", key)
        return previous
    out.mkdir(parents=True, exist_ok=True)
    for name in (*CHUNK_FILES.values(), "docs.jsonl"):
        _link(tokens_dir / name, out / name)
    chunks = np.load(out / "chunks.npy")
    seq2chunk = np.load(out / "seq2chunk.npy")
    texts = read_docs_jsonl(out / "docs.jsonl")
    encoder = load_encoder(variant.encoder, cfg.device)
    started = time.perf_counter()
    embeddings, stats = embed_chunks(variant.chunking, encoder, t5, texts, chunks, seq2chunk,
                                     variant.macro_size, variant.overlap)
    embed_seconds = time.perf_counter() - started
    if embeddings.shape[0] != chunks.shape[0]:
        raise RuntimeError(f"{key}: {embeddings.shape[0]} embeddings for {chunks.shape[0]} chunks")
    np.save(out / "embeddings.npy", embeddings)
    write_index_spec(out)
    num_chunks = int(chunks.shape[0])
    index_type = auto_index_type(num_chunks, cfg.pq_m) if cfg.index_type == "auto" else cfg.index_type
    if encoder.dim % cfg.pq_m:
        raise ValueError(f"pq_m={cfg.pq_m} must divide the {variant.encoder} dimension {encoder.dim}")
    started = time.perf_counter()
    train_index(out / "index.spec.json", index_type, out / trained_index_name(index_type), num_chunks)
    populate_index(out / "index.spec.json", out / trained_index_name(index_type), out / populated_index_name(index_type))
    entry = {
        "fingerprint": fingerprint, "path": str(out.relative_to(cfg.data_dir)), "variant": variant.name,
        "encoder": variant.encoder, "chunking": variant.chunking, "macro_size": variant.macro_size,
        "overlap": variant.overlap, "dim": encoder.dim, "documents": len(texts), "chunks": num_chunks,
        "index_type": index_type, "populated_index": populated_index_name(index_type),
        "warnings": index_warnings(num_chunks, index_type), "embedding": stats.public_dict(),
        "seconds": {"embed": round(embed_seconds, 3), "faiss": round(time.perf_counter() - started, 3)},
        "created_at": _now(),
    }
    LOGGER.info("%s: %d chunks, %s, embed %.1fs", key, num_chunks, index_type, embed_seconds)
    return entry


def run_index(cfg: ExperimentConfig, bundle, variants: list[Variant], force: bool = False) -> dict[str, Any]:
    t5 = get_tokenizer()
    manifest = _load_manifest(cfg)
    entries = manifest.setdefault("entries", {})
    train, holdout = deterministic_holdout(bundle.documents, cfg.holdout_fraction, cfg.seed) if cfg.paper else ([], [])
    for collection, documents in _collections(cfg, bundle.documents).items():
        tracks = {"qa": documents}
        if cfg.paper:
            languages = {item.language for item in documents}
            tracks["paper_db"] = [item for item in train if item.language in languages]
            val_docs = [item for item in holdout if item.language in languages]
        for track, docs in tracks.items():
            _tokens(cfg, collection, track, docs, t5)
            for variant in variants:
                entries[f"{collection}/{track}/{variant.name}"] = _variant_index(
                    cfg, collection, track, variant, t5, entries, force)
                write_json(_manifest_path(cfg), manifest)
        if cfg.paper:
            val_tokens = _tokens(cfg, collection, "paper_val", val_docs, t5)
            for variant in variants:
                db = entries[f"{collection}/paper_db/{variant.name}"]
                val_dir = cfg.data_dir / collection / "paper_val" / variant.name
                val_dir.mkdir(parents=True, exist_ok=True)
                for name in CHUNK_FILES.values():
                    _link(cfg.data_dir / collection / "paper_val" / "tokens" / name, val_dir / name)
                # write_eval_spec points at ../{db_dir.name}; the db lives one level further up.
                spec_path = write_eval_spec(val_dir, cfg.data_dir / collection / "paper_db" / variant.name,
                                            eval_set=f"{collection}_holdout", dbname=f"{collection}_{variant.name}",
                                            index_type=db["index_type"])
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
                for field in ("faiss_index", "index_spec"):
                    spec["neighbours"][field] = f"../../paper_db/{variant.name}/{Path(spec['neighbours'][field]).name}"
                write_json(spec_path, spec)
                entries[f"{collection}/paper_val/{variant.name}"] = {
                    "path": str(val_dir.relative_to(cfg.data_dir)), "spec": str(spec_path.relative_to(cfg.data_dir)),
                    "documents": val_tokens["sequences"], "chunks": val_tokens["chunks"],
                    "holdout_ids": val_tokens["document_ids"],
                }
    manifest.update({"schema_version": SCHEMA, "dataset": cfg.dataset, "updated_at": _now(),
                     "corpus_fingerprint": _corpus_fingerprint(bundle.documents)})
    write_json(_manifest_path(cfg), manifest)
    return manifest


# --------------------------------------------------------------------------- QA / retrieval

def _document_evidence(chunk_ids, distances, chunk2seq, ordered, limit: int = 10,
                       used: int = NUM_NEIGHBOURS) -> list[RetrievedEvidence]:
    """Paper-style document ranking: first occurrence of each document in the chunk ranking."""

    evidence: list[RetrievedEvidence] = []
    seen: set[str] = set()
    for rank, (chunk_id, distance) in enumerate(zip(chunk_ids, distances), 1):
        if chunk_id < 0 or chunk_id >= len(chunk2seq):
            continue
        document = ordered[int(chunk2seq[chunk_id])]
        if document.id in seen:
            continue
        seen.add(document.id)
        evidence.append(RetrievedEvidence(
            source_id=document.id, chunk_id=str(chunk_id), text="", rerank_score=-float(distance),
            metadata={"source_path": document.source_path, "aliases": list(document.aliases),
                      "faiss_distance": float(distance), "chunk_rank": rank,
                      "used_by_generator": rank <= used},
        ))
        if len(evidence) >= limit:
            break
    return evidence


def _ordered_for(cfg: ExperimentConfig, collection: str, documents, index_dir: Path):
    ordered = ordered_documents(documents)
    lines = read_docs_jsonl(index_dir / "docs.jsonl")
    if len(lines) != len(ordered) or any(text != doc.text for text, doc in zip(lines, ordered)):
        raise ValueError(f"{index_dir}/docs.jsonl does not match the current corpus; re-run the index stage")
    return np.load(index_dir / "chunk2seq.npy"), ordered


def _question_groups(cfg: ExperimentConfig, questions) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for item in questions:
        if item.available:
            groups.setdefault(collection_name(cfg.dataset, item.language), [])
            if item.question not in groups[collection_name(cfg.dataset, item.language)]:
                groups[collection_name(cfg.dataset, item.language)].append(item.question)
    return groups


def _retrieval_rows(cfg: ExperimentConfig, encoder, index_dir: Path, entry: dict, questions: list[str]) -> list[dict]:
    """Neighbour export only (P8 query: the 64-token question chunk), without the RETRO model."""

    import faiss

    from .piperag_modern.qa import build_prompt

    t5 = get_tokenizer()
    index = faiss.read_index(str(index_dir / entry["populated_index"]))
    index.nprobe = cfg.nprobe
    rows = []
    for question in questions:
        started = time.perf_counter()
        query = t5.decode(build_prompt(t5, question)[0], skip_special_tokens=True)
        distances, ids = index.search(encoder.encode_queries([query]), cfg.export_neighbours)
        rows.append({"question": question, "generated_answer": "", "retrieved_chunk_ids": [int(i) for i in ids[0]],
                     "retrieved_distances": [float(d) for d in distances[0]],
                     "generate_ms": (time.perf_counter() - started) * 1000})
    return rows


def _qa_rows(cfg: ExperimentConfig, encoder, index_dir: Path, entry: dict, questions: list[str], stale: bool) -> list[dict]:
    from .piperag_modern.qa import QASettings, RetroQA

    qa = RetroQA(QASettings(
        retro_config=cfg.model_dir / "retro.json", checkpoint=cfg.model_dir / "model.ckpt",
        index_path=index_dir / entry["populated_index"], spec_file=index_dir / "index.spec.json",
        num_neighbours=NUM_NEIGHBOURS, num_continuation_chunks=CONTINUATION_CHUNKS,
        min_len=cfg.total_length, max_len=cfg.total_length, use_stale=stale, nprobe=cfg.nprobe,
        omp_threads=cfg.omp_threads, export_neighbours=cfg.export_neighbours, device=cfg.device,
    ), encoder)
    rows = []
    for position, question in enumerate(questions):
        rows.append(qa.answer(question))
        LOGGER.info("%s %d/%d", "piperag" if stale else "retro", position + 1, len(questions))
    return rows


def _write_output(output: Path, rows: list[dict], config: dict[str, Any]) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "predictions.jsonl", rows)
    summary = summarize(rows)
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", {
        "schema_version": SCHEMA, "created_at": _now(), "technique": config["technique"],
        "dataset": config["dataset"], "prediction_records": len(rows), "python": platform.python_version(),
        "engine": ENGINE, "files": ["manifest.json", "predictions.jsonl", "metrics.json", "config.json"],
    })
    return summary


def run_evaluate(
    cfg: ExperimentConfig, bundle, output: Path, variants: list[Variant], generators: tuple[str, ...],
    retrieval_only: bool = False, limit: int | None = None,
) -> dict[str, dict]:
    import transformers

    manifest = _load_manifest(cfg)
    questions = bundle.questions_for_split(cfg.evaluation_split)
    if limit:
        questions = questions[:limit]
    groups = _question_groups(cfg, questions)
    collections = _collections(cfg, bundle.documents)
    checkpoint_sha = None if retrieval_only else _sha256(cfg.model_dir / "model.ckpt")
    if not retrieval_only and checkpoint_sha is None:
        raise FileNotFoundError(f"RETRO checkpoint not found: {cfg.model_dir / 'model.ckpt'} (use --retrieval-only without it)")
    reports: dict[str, dict] = {}
    runs = [("retrieval", None)] if retrieval_only else [(g, g == "piperag") for g in generators]
    for variant in variants:
        encoder = load_encoder(variant.encoder, cfg.device)
        for generator, stale in runs:
            technique = f"{generator}_{variant.name}"
            answers: dict[tuple[str, str], dict[str, Any]] = {}
            indexes = {}
            for collection, texts in groups.items():
                entry = manifest.get("entries", {}).get(f"{collection}/qa/{variant.name}")
                if not entry or entry.get("fingerprint") is None:
                    raise FileNotFoundError(f"No index for {collection}/qa/{variant.name}; run the index stage first")
                indexes[collection] = entry
                index_dir = cfg.data_dir / entry["path"]
                rows = (_retrieval_rows(cfg, encoder, index_dir, entry, texts) if retrieval_only
                        else _qa_rows(cfg, encoder, index_dir, entry, texts, bool(stale)))
                chunk2seq, ordered = _ordered_for(cfg, collection, collections[collection], index_dir)
                (output / technique).mkdir(parents=True, exist_ok=True)
                write_jsonl(output / technique / f"raw_{collection}.jsonl", rows)
                for row in rows:
                    ids = row.get("retrieved_chunk_ids") or []
                    answers[(collection, row["question"])] = {
                        "prediction": str(row.get("generated_answer") or ""),
                        "context": "[RETRO neighbours: first chunks of the exported ranking]",
                        "evidence": _document_evidence(ids, row.get("retrieved_distances") or [], chunk2seq, ordered),
                        "diagnostics": {
                            "generator_neighbours": NUM_NEIGHBOURS, "exported_chunks": len(ids),
                            "top_chunk_ids": ids[:10], "engine": ENGINE, "generate_ms": row.get("generate_ms"),
                            "use_stale": bool(stale), "variant": variant.name, "encoder": variant.encoder,
                            "chunking": variant.chunking, "index_type": entry["index_type"], "nprobe": cfg.nprobe,
                            "retrieval_unit": "document (first occurrence in chunk ranking)",
                        },
                    }
            decoding = None if retrieval_only else {
                "engine": "greedy_generate (transformers 4.21 greedy_search semantics)", "do_sample": False,
                "num_beams": 1, "no_repeat_ngram_size": 3, "min_length": cfg.total_length,
                "max_length": cfg.total_length, "use_stale": bool(stale),
            }
            records = evaluate_questions(questions, ReplayPipeline(technique, answers), cfg.dataset, technique,
                                         f"retro:{checkpoint_sha}" if checkpoint_sha else f"retrieval:{variant.encoder}",
                                         manifest.get("corpus_fingerprint", ""), decoding)
            for record in records:
                generate_ms = record.diagnostics.get("generate_ms")
                if generate_ms is not None:
                    record.latency_ms = round(float(generate_ms), 3)
            reports[technique] = _write_output(output / technique, [item.to_dict() for item in records], {
                "technique": technique, "dataset": cfg.dataset, "generator": generator, "variant": variant.name,
                "retrieval_only": retrieval_only, "decoding": decoding, "experiment": cfg.public_dict(),
                "indexes": indexes, "model_sha256": checkpoint_sha, "question_limit": limit,
                "versions": {"transformers": transformers.__version__},
            })
    return reports


# --------------------------------------------------------------------------- RETRO-ICL (PLAN.md §2.4)

def icl_technique_name(k: int, variant: str, suffix: str = "", profile: str | None = None,
                       default_profile: str | None = None) -> str:
    name = f"retro_icl_k{k}_{variant}{suffix}"
    if profile and profile != default_profile:
        name += f"__{profile}"
    return name


def run_evaluate_icl(
    cfg: ExperimentConfig, bundle, output: Path, variants: list[Variant], profile: str | None = None,
    limit: int | None = None, ks: tuple[int, ...] | None = None, runtime=None,
) -> dict[str, dict]:
    """RETRO retrieval + DiLLeMa prompt + one generator profile; one technique per (variant, k).

    The generator is loaded once and reused for every variant and ``k``. Indexes come
    from the index stage (``{collection}/qa/{variant}``), the same files the RETRO run reads.
    """

    import transformers

    from .icl.context import ContextPacker
    from .icl.pipeline import CollectionResources, RetroICLPipeline, timed_latency
    from .icl.retriever import RetroChunkRetriever

    icl = cfg.icl
    ks = tuple(ks or icl.k)
    spec = cfg.generation_spec(profile)
    default_profile = str((cfg.raw.get("generator") or {}).get("active") or "") or None
    manifest = _load_manifest(cfg)
    questions = bundle.questions_for_split(cfg.evaluation_split)
    if limit:
        questions = questions[:limit]
    groups = _question_groups(cfg, questions)
    collections = _collections(cfg, bundle.documents)
    t5 = get_tokenizer()
    owns_runtime = runtime is None
    runtime = runtime or spec.runtime()
    reranker = None
    if icl.rerank:
        from ..dillema.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(icl.reranker_model, cfg.device)
    decoding = {**spec.decoding_dict(), "engine": getattr(runtime, "kind", type(runtime).__name__),
                "prompt": "dillema.generation.base_prompt", "profile": spec.profile}
    reports: dict[str, dict] = {}
    try:
        for variant in variants:
            encoder = load_encoder(variant.encoder, cfg.device)
            resources: dict[str, Any] = {}
            indexes = {}
            for collection in groups:
                entry = manifest.get("entries", {}).get(f"{collection}/qa/{variant.name}")
                if not entry or entry.get("fingerprint") is None:
                    raise FileNotFoundError(f"No index for {collection}/qa/{variant.name}; run the index stage first")
                indexes[collection] = entry
                index_dir = cfg.data_dir / entry["path"]
                chunk2seq, ordered = _ordered_for(cfg, collection, collections[collection], index_dir)
                seq2chunk = np.load(index_dir / "seq2chunk.npy")
                retriever = RetroChunkRetriever.open(index_dir / entry["populated_index"], encoder, cfg.nprobe,
                                                     icl.query_mode, t5)
                packer = ContextPacker(ordered, seq2chunk, chunk2seq, t5, CONTINUATION_CHUNKS, CHUNK_SIZE,
                                       icl.context_source)

                def evidence(ids, distances, used, _c2s=chunk2seq, _ordered=ordered):
                    return _document_evidence(ids, distances, _c2s, _ordered, used=used)

                resources[collection] = CollectionResources(retriever, packer, evidence)
            for k in ks:
                technique = icl_technique_name(k, variant.name, icl.suffix(), spec.profile, default_profile)
                available = [q for q in questions if q.available]
                pipeline = RetroICLPipeline(technique, resources, runtime, k=k,
                                            export_neighbours=cfg.export_neighbours, reranker=reranker,
                                            rerank_candidates=icl.rerank_candidates)
                for item in available[:icl.warmup]:
                    pipeline.answer(collection_name(cfg.dataset, item.language), item.question)
                pipeline.answered, pipeline.total, pipeline.started = 0, len(available), time.perf_counter()
                LOGGER.info("%s: answering %d questions (k=%d, profile=%s)", technique, len(available), k,
                            spec.profile)
                records = evaluate_questions(questions, pipeline, cfg.dataset, technique, spec.fingerprint(),
                                             manifest.get("corpus_fingerprint", ""), decoding)
                for record in records:
                    if record.status in {"ok", "abstention", "no_evidence"}:
                        record.latency_ms = timed_latency(record.diagnostics)
                    record.diagnostics.update({"variant": variant.name, "encoder": variant.encoder,
                                               "chunking": variant.chunking, "nprobe": cfg.nprobe,
                                               "engine": "experiment_2.icl"})
                reports[technique] = _write_output(output / technique, [item.to_dict() for item in records], {
                    "technique": technique, "dataset": cfg.dataset, "generator": "retro_icl",
                    "variant": variant.name, "k": k, "retro_icl": icl.public_dict(),
                    "generator_spec": spec.public_dict(), "generator_fingerprint": spec.fingerprint(),
                    "decoding": decoding, "experiment": cfg.public_dict(), "indexes": indexes,
                    "question_limit": limit, "torch_dtype": str(getattr(getattr(runtime, "model", None), "dtype", "")),
                    "latency_definition": "embedding + search + rerank + context + generation (export search excluded)",
                    "versions": {"transformers": transformers.__version__},
                })
                LOGGER.info("%s: %d records written to %s", technique, len(records), output / technique)
            del encoder
    finally:
        if owns_runtime:
            del runtime
    return reports


# --------------------------------------------------------------------------- perplexity

def run_perplexity(cfg: ExperimentConfig, output: Path, variants: list[Variant], modes: tuple[str, ...]) -> list[dict]:
    from .piperag_modern.perplexity import evaluate_perplexity

    if not cfg.paper:
        raise ValueError("set experiment.paper: true and re-run the index stage to build the perplexity holdout")
    manifest = _load_manifest(cfg)
    rows = []
    for key, entry in sorted(manifest.get("entries", {}).items()):
        collection, track, name = key.split("/")
        if track != "paper_val" or name not in {v.name for v in variants}:
            continue
        variant = cfg.variant(name)
        encoder = load_encoder(variant.encoder, cfg.device)
        for mode in modes:
            started = time.perf_counter()
            result = evaluate_perplexity(
                cfg.data_dir / entry["spec"], cfg.model_dir / "retro.json", cfg.model_dir / "model.ckpt", encoder,
                mode=mode, max_len=cfg.perplexity_max_len, nprobe=cfg.nprobe,
                batch_size=cfg.perplexity_batch_size, device=cfg.device,
            )
            rows.append({"collection": collection, "variant": name, "encoder": variant.encoder,
                         "chunking": variant.chunking, **result, "seconds": round(time.perf_counter() - started, 3)})
            LOGGER.info("perplexity %s %s %s: %.3f", collection, name, mode, result["perplexity"])
    write_json(output / "perplexity.json", rows)
    return rows
