"""Replicate the BEIR evaluation of jina-ai/late-chunking (``run_chunked_eval.py``) without mteb.

Same protocol as ``AbsTaskChunkedRetrieval`` @ 1d3bb02:

* document text ``f"{title} {text}"``; fixed-size chunks of ``chunk_size`` model tokens
  (no special tokens), spans shifted for ``[CLS]``/``[SEP]`` (``extend_special_tokens``);
* late: one forward pass per document (batch 1), optional truncation / long late
  chunking, ``chunked_pooling``; naive: each chunk decoded from its token ids and
  encoded on its own;
* chunk embeddings L2-normalized, scored by dot product with the query embedding,
  document score = best chunk score, ``ignore_identical_ids``;
* nDCG@10 with linear gains (``pytrec_eval`` ``ndcg_cut_10``), test split.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from .pooling import chunked_pooling, embed_with_overlap, extend_special_tokens

LOGGER = logging.getLogger(__name__)
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{task}.zip"
# README of jina-ai/late-chunking, jina-embeddings-v2-small-en, fixed 256-token chunks (nDCG@10, %).
REFERENCE = {
    "scifact": {"naive": 64.20, "late": 66.10, "no_chunking": 63.89},
    "trec-covid": {"naive": 63.36, "late": 64.70, "no_chunking": 65.18},
    "fiqa": {"naive": 33.25, "late": 33.84, "no_chunking": 33.43},
    "nfcorpus": {"naive": 23.46, "late": 29.98, "no_chunking": 30.40},
}


def download(task: str, data_dir: Path) -> Path:
    target = data_dir / task
    if (target / "corpus.jsonl").is_file():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{task}.zip"
    if not archive.is_file():
        LOGGER.info("downloading %s", BEIR_URL.format(task=task))
        urllib.request.urlretrieve(BEIR_URL.format(task=task), archive)
    root = data_dir.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in {archive}: {member}")
        handle.extractall(root)
    return target


def load_task(path: Path, split: str = "test"):
    corpus = {}
    for line in (path / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        corpus[str(row["_id"])] = f"{row.get('title', '')} {row['text']}"
    queries_all = {str(row["_id"]): row["text"] for row in map(json.loads, (path / "queries.jsonl").read_text(encoding="utf-8").splitlines())}
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {qid: queries_all[qid] for qid in qrels if qid in queries_all}
    return corpus, queries, qrels


def ndcg_at_10(qrels: dict[str, dict[str, int]], results: dict[str, dict[str, float]]) -> float:
    scores = []
    for qid, rels in qrels.items():
        ranked = sorted(results.get(qid, {}).items(), key=lambda item: (-item[1], item[0]))[:10]
        dcg = sum(rels.get(did, 0) / math.log2(rank + 2) for rank, (did, _) in enumerate(ranked))
        ideal = sorted((v for v in rels.values() if v > 0), reverse=True)[:10]
        idcg = sum(v / math.log2(rank + 2) for rank, v in enumerate(ideal))
        scores.append(dcg / idcg if idcg else 0.0)
    return 100 * sum(scores) / len(scores) if scores else 0.0


def token_spans(tokenizer, text: str, chunk_size: int) -> list[tuple[int, int]]:
    n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size) if min(i + chunk_size, n) - i > 0]


def _rank(query_embs: np.ndarray, chunk_embs: np.ndarray, owners: list[str], query_ids: list[str], top_k: int = 100):
    chunk_embs = chunk_embs / np.linalg.norm(chunk_embs, axis=1, keepdims=True)
    results: dict[str, dict[str, float]] = {}
    for start in range(0, len(query_ids), 64):
        sims = query_embs[start:start + 64] @ chunk_embs.T
        for row, qid in enumerate(query_ids[start:start + 64]):
            order = np.argsort(-sims[row])[: top_k * 20]
            docs: dict[str, float] = {}
            for idx in order:
                did = owners[idx]
                if did == qid or did in docs:
                    continue
                docs[did] = float(sims[row, idx])
                if len(docs) >= top_k:
                    break
            results[qid] = docs
    return results


def evaluate_task(task: str, encoder, chunk_size: int, macro_size: int, overlap: int, truncate: int,
                  data_dir: Path) -> dict:
    corpus, queries, qrels = load_task(download(task, data_dir))
    tokenizer = encoder.tokenizer
    query_ids = list(queries)
    query_embs = encoder.encode_queries([queries[q] for q in query_ids])
    doc_ids = list(corpus)
    result = {"task": task, "documents": len(doc_ids), "queries": len(query_ids)}

    started = time.perf_counter()
    late_embs, late_owner = [], []
    for position, did in enumerate(doc_ids):
        text = corpus[did]
        spans = extend_special_tokens(token_spans(tokenizer, text, chunk_size))
        inputs = tokenizer(text, return_tensors="pt", truncation=truncate > 0 and macro_size <= 0,
                           max_length=truncate if truncate > 0 and macro_size <= 0 else None)
        hidden = embed_with_overlap(lambda i, m: encoder.token_embeddings(i, m), inputs["input_ids"],
                                    inputs["attention_mask"], macro_size, overlap)[0]
        limit = truncate if truncate > 0 and macro_size <= 0 else None
        for emb in chunked_pooling(hidden, spans, max_length=limit):
            late_embs.append(emb)
            late_owner.append(did)
        if position % 1000 == 0:
            LOGGER.info("%s late %d/%d", task, position, len(doc_ids))
    result["late_seconds"] = round(time.perf_counter() - started, 1)
    result["late_chunks"] = len(late_embs)
    result["late"] = ndcg_at_10(qrels, _rank(query_embs, np.vstack(late_embs), late_owner, query_ids))

    started = time.perf_counter()
    texts, owners = [], []
    for did in doc_ids:
        ids = tokenizer(corpus[did], add_special_tokens=False)["input_ids"]
        for start, end in token_spans(tokenizer, corpus[did], chunk_size):
            texts.append(tokenizer.decode(ids[start:end]))
            owners.append(did)
    naive = encoder.encode_passages(texts)
    result["naive_seconds"] = round(time.perf_counter() - started, 1)
    result["naive_chunks"] = len(texts)
    result["naive"] = ndcg_at_10(qrels, _rank(query_embs, naive, owners, query_ids))
    result["reference"] = REFERENCE.get(task)
    return result


def run_beir(tasks, encoder_key: str, chunk_size: int, macro_size: int, overlap: int, truncate: int,
             data_dir: Path, output: Path, device=None) -> dict:
    from ..encoders import load_encoder

    encoder = load_encoder(encoder_key, device)
    torch.set_grad_enabled(False)
    rows = []
    for task in tasks:
        row = evaluate_task(task, encoder, chunk_size, macro_size, overlap, truncate, data_dir)
        row.update({"encoder": encoder_key, "chunk_size": chunk_size, "macro_size": macro_size,
                    "overlap": overlap, "truncate": truncate})
        rows.append(row)
        LOGGER.info("%s: naive %.2f late %.2f (reference %s)", task, row["naive"], row["late"], row["reference"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "beir.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"results": rows}
