"""Build the equivalence golden set with the *vendored* upstream code under transformers 4.21.

Run with the legacy interpreter (see ``tools/make_golden.sh``)::

    legacy-venv/bin/python golden_legacy.py --work artifacts/experiment/golden

It never imports the ported code. Everything below calls the unmodified files in
``techniques/piperag`` (scripts by subprocess, classes by import) exactly as the
benchmark runner does, on a tiny randomly initialised RETRO checkpoint, because
the real ``model.ckpt`` is supplied manually and only the code path matters here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[2] / "piperag"
TINY_CONFIG = {
    "num_embeddings": 32128, "pad_token_idx": 0, "chunk_size": 64, "dropout_p": 0.1,
    "enc_hidden_dim": 64, "enc_num_layers": 2, "enc_ffn_dim": 128, "enc_num_heads": 2, "enc_qkv_dim": 64,
    "enc_ca_layers": [1], "enc_sa_pos_bias_num_buckets": 256, "enc_ca_pos_bias_num_buckets": 192,
    "dec_hidden_dim": 64, "dec_num_layers": 4, "dec_ffn_dim": 128, "dec_num_heads": 2, "dec_qkv_dim": 64,
    "dec_cca_layers": [1, 3], "dec_sa_pos_bias_num_buckets": 1024, "dec_cca_pos_bias_num_buckets": 192,
}
CHUNK_FILES = {"chunks": "chunks.npy", "seq2chunk": "seq2chunk.npy", "chunk2seq": "chunk2seq.npy"}


def auto_index_type(num_chunks: int, pq_m: int) -> str:
    # Same formula as techniques/piperag/config.py:auto_index_type.
    nlist = 1
    while nlist * 2 * 39 <= num_chunks and nlist * 2 <= 65536:
        nlist *= 2
    nbits = 8
    while nbits > 1 and (1 << nbits) > num_chunks:
        nbits -= 1
    return f"IVF{nlist},PQ{pq_m}" + ("" if nbits == 8 else f"x{nbits}")


def run(argv: list, cwd: Path, log) -> str:
    env = dict(os.environ, WORKSPACE=str(VENDOR))
    done = subprocess.run([str(a) for a in argv], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(f"$ {' '.join(map(str, argv))}\n{done.stdout}\n")
    if done.returncode:
        raise SystemExit(f"failed: {argv}\n{done.stdout[-3000:]}")
    return done.stdout


def tokenize(src: Path, out: Path, log, text_lines: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    docs = out / "docs.jsonl"
    docs.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in text_lines), encoding="utf-8")
    max_chunks = max(1, 2 * sum((len(t) + 1) // 64 + 1 for t in text_lines))
    run([sys.executable, "tokenize_and_chunk.py", docs, "--chunks-out", out / "chunks.npy",
         "--seq2chunk-index-out", out / "seq2chunk.npy", "--chunk2seq-index-out", out / "chunk2seq.npy",
         "--max-chunks", max_chunks, "--chunk-size", 64], VENDOR / "src" / "data", log)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pq-m", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=4)
    parser.add_argument("--total-length", type=int, default=96)
    parser.add_argument("--ppl-max-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    work = args.work.resolve()
    sys.path[:0] = [str(VENDOR / "src"), str(VENDOR / "qa"), str(VENDOR / "inference")]
    import faiss  # noqa: F401  (upstream: faiss before pytorch lightning)
    import numpy as np
    import torch
    import pytorch_lightning as pl
    import transformers

    log = (work / "legacy.log").open("w", encoding="utf-8")
    texts = [json.loads(l)["text"] for l in (work / "docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout = [json.loads(l)["text"] for l in (work / "holdout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    db, val = work / "db", work / "val"

    # 1. index: tokenize_and_chunk -> embed_chunks -> train_faiss_index -> populate_faiss_index (upstream scripts)
    tokenize(work, db, log, texts)
    run([sys.executable, "embed_chunks.py", "--input", db / "chunks.npy", "--output", db / "embeddings.npy"], VENDOR / "src" / "data", log)
    num_chunks = int(np.load(db / "chunks.npy").shape[0])
    index_type = auto_index_type(num_chunks, args.pq_m)
    (db / "index.spec.json").write_text(json.dumps([{**CHUNK_FILES, "embeddings": "embeddings.npy"}], indent=2), encoding="utf-8")
    run([sys.executable, "train_faiss_index.py", "--spec", db / "index.spec.json", "--index-type", index_type,
         "--max-training-vectors", num_chunks, "--output", db / f"{index_type}_trained.index"], VENDOR / "src" / "data", log)
    run([sys.executable, "populate_faiss_index.py", "--spec", db / "index.spec.json",
         "--trained-index", db / f"{index_type}_trained.index", "--output-index", db / f"{index_type}_populated.index"],
        VENDOR / "src" / "data", log)
    tokenize(work, val, log, holdout)
    (val / "val.spec.json").write_text(json.dumps({
        "eval_set": "golden_holdout", "dbname": "golden_db", "index_type": index_type, "shards": [dict(CHUNK_FILES)],
        "neighbours": {"faiss_index": f"../db/{index_type}_populated.index", "index_spec": "../db/index.spec.json"},
    }, indent=2), encoding="utf-8")

    # 2. tiny random RETRO checkpoint in Lightning format
    from modeling_retro import RetroConfig
    from train_retro import RetroModelLMHeadLightning
    (work / "retro_tiny.json").write_text(json.dumps(TINY_CONFIG, indent=2), encoding="utf-8")
    torch.manual_seed(args.seed)
    model = RetroModelLMHeadLightning(RetroConfig(**TINY_CONFIG))
    torch.save({"state_dict": model.state_dict(), "pytorch-lightning_version": pl.__version__,
                "hyper_parameters": {}, "epoch": 0, "global_step": 0}, work / "model_tiny.ckpt")

    # 3. logits of a fixed forward pass (upstream loader)
    model = RetroModelLMHeadLightning.load_from_checkpoint(str(work / "model_tiny.ckpt"), config=RetroConfig(**TINY_CONFIG)).eval()
    chunks = torch.from_numpy(np.load(db / "chunks.npy").astype(np.int64))
    input_ids = chunks[:2].reshape(1, 128)
    neighbour_ids = torch.stack([torch.cat([chunks[i + 2], chunks[i + 3]]) for i in range(4)]).reshape(1, 2, 2, 128)
    with torch.no_grad():
        logits = model(input_ids, neighbour_ids).logits[0]
    np.save(work / "golden_logits.npy", logits[[0, 63, 64, 127]].numpy())
    torch.save({"input_ids": input_ids, "neighbour_ids": neighbour_ids}, work / "golden_logits_inputs.pt")

    # 4. QA with upstream qa/generate_answer_using_faiss.py (retro: stale 0, piperag: stale 1)
    questions = work / "questions.jsonl"
    n_questions = sum(1 for l in questions.read_text(encoding="utf-8").splitlines() if l.strip())
    for variant, stale in (("retro", 0), ("piperag", 1)):
        run([sys.executable, "generate_answer_using_faiss.py", "--retro-config", work / "retro_tiny.json",
             "--checkpoint", work / "model_tiny.ckpt", "--num-neighbours", 2, "--num-continuation-chunks", 1,
             "--index_dir", db / f"{index_type}_populated.index", "--spec_file", db / "index.spec.json",
             "--min_len", args.total_length, "--max_len", args.total_length, "--use-stale", stale,
             "--export-neighbours", 10, "--nprobe", args.nprobe, "--target-total-lines", n_questions,
             "--input-file", questions, "--out-file", work / f"answers_{variant}.jsonl"], VENDOR / "qa", log)

    # 5. query embeddings (upstream SentenceTransformer("all-MiniLM-L6-v2"))
    from sentence_transformers import SentenceTransformer
    probe = ["Bagaimana proses verifikasi data mahasiswa?", "", "Question: what is RETRO?\n Answer:"]
    st = SentenceTransformer("all-MiniLM-L6-v2")
    np.save(work / "golden_query_embeddings.npy", st.encode(probe, convert_to_numpy=True, output_value="sentence_embedding", normalize_embeddings=True))
    (work / "golden_query_texts.json").write_text(json.dumps(probe), encoding="utf-8")

    # 6. perplexity with upstream get_realtime_retrieval_retro_dataset_from_spec + trainer.test
    from functools import partial
    from torch.utils.data import DataLoader
    from train_retro import get_realtime_retrieval_retro_dataset_from_spec, retro_collate_fn
    modes = {"original": (0, 0, 0, 0), "stale": (1, 1, 0, 0), "no_retrieval": (0, 0, 1, 0), "one_retrieval": (0, 0, 0, 1)}
    perplexity = {}
    for mode, (staleness, remove_stale, no_retrieval, one_retrieval) in modes.items():
        ds = get_realtime_retrieval_retro_dataset_from_spec(
            spec_file=val / "val.spec.json", num_neighbours=2, continuation_chunks=1, pad_token_idx=0,
            max_len=args.ppl_max_len, use_gpus=False, staleness=staleness, stale_steps=None,
            remove_stale_context=remove_stale, no_retrieval=no_retrieval, one_retrieval=one_retrieval,
            retrieval_interval=64, nprobe=args.nprobe)
        dl = DataLoader(ds, batch_size=2, collate_fn=partial(retro_collate_fn, pad_token_idx=0), num_workers=0)
        model = RetroModelLMHeadLightning.load_from_checkpoint(str(work / "model_tiny.ckpt"), config=RetroConfig(**TINY_CONFIG), strict=False)
        model.set_retrieval_interval(64)
        trainer = pl.Trainer(logger=False, enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1)
        result = trainer.test(model, dataloaders=dl, verbose=False)[0]
        perplexity[mode] = {"test_loss": float(result["test_loss"]), "perplexity": float(result["perplexity"])}

    (work / "golden.json").write_text(json.dumps({
        "index_type": index_type, "num_chunks": num_chunks, "nprobe": args.nprobe,
        "total_length": args.total_length, "ppl_max_len": args.ppl_max_len, "perplexity": perplexity,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__,
                     "pytorch_lightning": pl.__version__, "python": sys.version.split()[0]},
    }, indent=2), encoding="utf-8")
    print(json.dumps({"index_type": index_type, "num_chunks": num_chunks, "perplexity": perplexity}, indent=2))


if __name__ == "__main__":
    main()
