# PipeRAG port to modern `transformers`: recorded changes

Source: the vendored tree `techniques/piperag/` (`amazon-science/piperag@b6eb158`
plus patches P1–P8, see `../piperag/PATCHES.md`). That tree is **not modified**;
`doctor`/`PROVENANCE.json` still check it. The port lives in
`piperag_modern/` and runs in the host environment (Python 3.12,
`torch 2.13`, `transformers 4.57.6`, `sentence-transformers 3.4.1`,
`faiss-cpu 1.16`), the same environment as DiLLeMa.

## Ported files

| Port | Vendored source | Change |
|---|---|---|
| `piperag_modern/modeling_retro.py` | `src/modeling_retro.py` | C1: `GenerationMixin` import and base class removed; `from retrieval` → `from .retrieval`. Model code otherwise byte-identical. |
| `piperag_modern/dataset_retro.py` | `src/dataset_retro.py` | C7: `sys.path` + `PerformanceModel` import removed; the perf-model dataset raises `NotImplementedError`. Other classes identical. |
| `piperag_modern/retrieval.py` | `src/retrieval.py` | Only `Retriever`, `RetrieverWithCache`, `DummyRetriever` (unchanged). HTTP index-service classes dropped (unused by QA/perplexity). |
| `piperag_modern/faiss_retrieval.py` | `qa/faiss_retrieval.py` (P2) | C3: encoder injected instead of `SentenceTransformer("all-MiniLM-L6-v2")`; index/encoder dimension check. |
| `piperag_modern/chunking.py` | `src/data/tokenize_and_chunk.py` | C6: functions instead of a CLI; same tokenizer (`t5-base` fast) and padding. |
| `piperag_modern/faiss_index.py` | `src/data/train_faiss_index.py`, `populate_faiss_index.py` | C6: single-shard CPU functions; same `index_factory(..., METRIC_L2)`, `train`, `add_with_ids`. |
| `piperag_modern/checkpoint.py` | `train_retro.RetroModelLMHeadLightning` | C2: `torch.load(weights_only=False)` + `load_state_dict` into `RetroModelLMHead` with `retrieval_interval=64`; no PyTorch Lightning. |
| `piperag_modern/generation.py` | `transformers==4.21.0` `GenerationMixin.generate/greedy_search` | C1: explicit greedy loop with 4.21's `NoRepeatNGramLogitsProcessor` → `MinLengthLogitsProcessor` order, `MaxLengthCriteria`, pad of finished rows, `past=None`. |
| `piperag_modern/qa.py` | `qa/generate_answer_using_faiss.py` (P1, P8) | C1/C3: same prompt (`Question: `…`\n Answer: `, zero left padding to 64, question truncation), same neighbour export query; `generate()` → `greedy_generate`. |
| `piperag_modern/perplexity.py` | `src/evaluate_retro_realtime_retrieval.py`, `train_retro.get_realtime_retrieval_retro_dataset_from_spec`, `retro_collate_fn`, `test_step` | C2/C3: `trainer.test` → plain loop, mean token loss over labels ≠ −100, `perplexity = exp(mean)`. Modes `original`, `stale`, `no_retrieval`, `one_retrieval`. |

## Change IDs

| ID | What | Why |
|---|---|---|
| C1 | No `GenerationMixin`; greedy decoding re-implemented with 4.21 semantics | `transformers.generation_utils` is gone and modern `generate()` requires `generation_config`, `can_generate()`, validated kwargs (`stale` is rejected) and the Cache API |
| C2 | Checkpoint loaded without Lightning | PL 1.9 does not run on the modern stack; `torch>=2.6` defaults to `weights_only=True` |
| C3 | Encoder is a parameter (`encoders.TextEncoder`) | Late chunking and Jina need the same encoder on index and query side |
| C6 | Data scripts as functions, no `$WORKSPACE`/`sys.path` hacks/`-`→`_` path rewrite | In-process pipeline |
| C7 | Performance-model dataset (`stale_dynamic_nprobe`) not ported | Needs upstream's GPU latency profiles; listed as a gap |

## Equivalence gates (`tests/test_equivalence.py`)

The golden set comes from the **vendored scripts** under `transformers==4.21.0`
(`tools/make_golden.sh`: Python 3.10 venv, `torch 2.4.0+cpu`,
`sentence-transformers 2.2.2`, `pytorch-lightning 1.9.5`, `faiss-cpu 1.7.4`),
on 12 ITS documents, 3 holdout documents and 6 test questions, with a tiny
randomly initialised RETRO checkpoint (`retro_tiny.json`: 2+4 layers, hidden 64,
full T5 vocabulary). The real `model.ckpt` is not in the repository; the gates
check the code path, which is the same for any weights.

| Gate | Check | Result (2026-12-07) |
|---|---|---|
| G1 | `chunks.npy`, `seq2chunk.npy`, `chunk2seq.npy` byte-identical (db and holdout) | pass |
| G2 | QA: exported top-10 chunk ids identical, distances within 1e-4, **generated answer strings identical** for `retro` (`--use-stale 0`) and `piperag` (`--use-stale 1`) | pass (6/6 + 6/6) |
| G3 | Logits of a fixed forward pass, max abs diff < 1e-4 | pass |
| G4 | MiniLM chunk embeddings cos ≥ 0.9999; query embeddings < 1e-5; same top-10 on the vendored FAISS index | pass |
| G5 | Perplexity (`original`, `stale`, `no_retrieval`, `one_retrieval`) relative diff < 1e-3 vs `exp(test_loss)` of Lightning `trainer.test` | pass |

Not covered: ONNX/`faiss_server` latency (`inference/`), performance-model
dynamic nprobe, training.
