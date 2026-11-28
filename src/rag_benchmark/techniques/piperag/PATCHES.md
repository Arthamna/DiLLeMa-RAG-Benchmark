# Vendored PipeRAG: registered patches

Source: `amazon-science/piperag` at commit `b6eb158` (Apache-2.0). This folder holds
two kinds of files:

- Upstream files: `src/`, `qa/`, `inference/`, `data/model/README.md`,
  `data/model/retro.json`, `README.md`, `LICENSE`, `NOTICE` and `ATTRIBUTION.txt`.
  Each one is a byte copy of upstream, except the files in the table below.
- DiLLeMa glue: `__init__.py`, `config.py`, `pipeline.py`, `runner.py`,
  `workspace.py`, `indexing.py`, `reporting.py` and these records
  (`PATCHES.md`, `PATCHES.diff`, `PROVENANCE.json`, `UPSTREAM_COMMIT`).

The patches add no comments to the upstream code. This table and `PATCHES.diff`
are the only description of each change. `PROVENANCE.json` lists the upstream
and vendored SHA-256 of each upstream file. `tests/test_retro.py` and
`rag-benchmark doctor` fail if a file differs from that manifest.

The RETRO checkpoint goes in `data/model/`, as upstream `data/model/README.md`
tells you. Git and Docker ignore every file in that folder except `README.md`
and `retro.json`.

The scripts still run the way upstream runs them. `$WORKSPACE` points at the
directory that contains `src/`, `qa/`, `inference/` and `data/`, and every script
runs from its own folder (`sys.path.append('../src')` and similar). No upstream
import was changed.

| ID | File | Change | Why | Changes results? |
|---|---|---|---|---|
| P1 | `qa/generate_answer_using_faiss.py` | Adds `--input-file`. The default is still upstream's `NQ-open.efficientqa.test.1.1.jsonl`. `answer_and_def_correct_predictions` is optional and defaults to `[]`. Questions longer than the room left in the 64-token chunk keep only their last tokens (upstream would hit a negative padding length and crash). | Lets the script run on ITS/UniQA questions. Reference answers are kept out of the worker input and joined back in the main evaluator. | Not for questions that fit (prompt, decoding and retrieval are unchanged). Over-long questions are truncated instead of crashing. |
| P2 | `qa/faiss_retrieval.py` | **New file (reconstruction).** Upstream imports `FaissRetriever` from this module but never committed it. It is built only from `faiss_server.FaissRetrievalService` (index/spec loading, `set_nprobe`, `Retrieve` token assembly and stale trimming) and `retrieval.RetrieverWithCache` / `IndexServiceRetriever` (cache, query decoding). The cache operates on CPU tokens and the returned neighbours are moved back to the query device. | Without it, `qa/` cannot run at all. Keeping cache keys and values on CPU avoids a CPU/CUDA comparison failure during GPU generation. | Not exactly known. It matches `faiss_server` byte for byte on neighbour tokens (tested), but the lost original cannot be checked. |
| P3 | `src/modeling_retro_inference.py` | In cached decoding, computes the single last row of the relative position bias (`query_offset`) and uses a `1×L` zero causal mask, instead of building the full `L×L` bias and mask and slicing them. | The `L×L` tensors at 1024 tokens run out of memory on a 16 GB GPU. | No. The result is mathematically identical (tested). |
| P4 | `inference/inference_client.py` | `PIPERAG_BOOTSTRAP_DEVICE` overrides the device used to load the PyTorch model that seeds the ONNX states. Unset keeps upstream behaviour (`cuda` if available). | Stops a second fp32 copy of the model from taking VRAM next to the ONNX sessions on small GPUs. | No. It only affects initial states, computed the same way on CPU. |
| P5a | `src/generate_retro_onnx.py` | Passes `dynamo=False` to both `torch.onnx.export` calls. | `torch>=2.9` switched the default exporter to dynamo. The RTX 50 series needs `torch 2.13`, so this keeps upstream's TorchScript exporter. | No. |
| P6 | `src/evaluation_perplexity_all.py` | `PIPERAG_MAX_EVAL_BATCH_SIZE` caps upstream's batch size when set. Unset keeps the upstream values. | Batches of 64 × 1024 tokens do not fit on small GPUs. | No. Perplexity is a token-level `MeanMetric`, so batch size does not change it. |
| P7 | `src/evaluation_perplexity_all.py`, `inference/evaluate_rag_performance.py` | `delete_entry` returns when the output pickle does not exist yet. | The first paper evaluation otherwise crashes before computing any result. | No. There are no rows to delete on a fresh run. |
| P8 | `qa/generate_answer_using_faiss.py` | Adds `--export-neighbours K` (default `0`, which keeps upstream output). With `K > 0`, before the timed `generate()` call, the script runs one extra `index.search` for the 64-token question chunk, using the same decoding, encoder, index and `nprobe` as `FaissRetriever.get_neighbours_for_chunk`. It writes `retrieved_chunk_ids` and `retrieved_distances` to each answer line. The runner passes `K = 10` and maps the ids to documents through `chunk2seq.npy`. | Upstream never exports the neighbours, so recall@k, MRR and nDCG were always 0. The first 2 ids are the neighbours that the generator receives for the question chunk. | No. The search runs outside the timed region and does not touch the retriever cache, the prompt or decoding. |

Library-version deviations (environment only, no code change) are listed in
`docker/Dockerfile.piperag` at the repository root: `torch 2.13+cu132` (needed for `sm_120`),
`onnxruntime-gpu 1.27` (CUDA 13; it needs Python 3.11, so `tokenizers 0.12.1`
is built from source), and `pytorch-lightning 1.9.5` (1.7.x does not
support torch 2.x). `transformers==4.21.0` stays pinned as in upstream, so
`transformers.generation_utils.GenerationMixin` imports unchanged.

## Upstream quirks kept as they are

- `evaluation_suite.TestConfig.eval` runs `.replace('-', '_')` on the perf-model
  paths. `$WORKSPACE` and its pickles must therefore not contain `-` (the image
  uses `/workspace`).
- `qa/generate_answer_using_faiss.py` uses `min_length = max_length`, which is
  the **total** length including the 64-token prompt. EOS is suppressed until
  then, and `no_repeat_ngram_size=3`.
- PipeRAG in `qa/` (`--use-stale 1`) only emulates staleness through
  `staleness_offset=64` on the neighbour tokens. Real asynchronous retrieval
  exists only in `inference/inference_client.py`.
