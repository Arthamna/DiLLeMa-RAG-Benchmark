# Eksperimen: PipeRAG/RETRO (transformers modern) × Late Chunking

Folder ini berisi:

- `piperag_modern/` — port PipeRAG/RETRO (`piperag@b6eb158` + patch P1–P8) yang
  jalan di environment host (`transformers 4.57`, `torch 2.13`,
  `sentence-transformers 3.4`, `faiss-cpu`). Tidak butuh Docker dan tidak
  mengubah folder vendor `techniques/piperag/`. Perubahannya tercatat di
  [PORT.md](PORT.md), dan kesetaraannya dengan kode vendor (transformers 4.21)
  dibuktikan oleh gerbang G1–G5.
- `late_chunking/` — late chunking dan long late chunking (Günther dkk.,
  arXiv:2409.04701), meniru `jina-ai/late-chunking@1d3bb02`. Ada juga replikasi
  BEIR (`beir.py`).
- `encoders/` — encoder chunk dan kueri yang bisa diganti
  (`minilm` = encoder upstream PipeRAG, `jina-v2-small` = model makalah).

Rencana dan keputusan desain: [PLAN.md](PLAN.md).

## Instalasi

Pakai venv repo (`.venv`, Python 3.12) dengan extra `experiment`:

```bash
bash scripts/setup_ubuntu.sh   # sudah menyertakan --extra experiment (INSTALL_EXPERIMENT=0 untuk melewati)
# atau langsung:
uv sync --locked --extra api --extra dev --extra hf --extra paper --extra quantized --extra experiment
```

Jangan hanya memakai `uv pip install`. `uv sync` berikutnya akan menghapus
faiss/einops lagi bila `--extra experiment` tidak ikut disebut.

Model diunduh dari Hugging Face dengan revisi yang di-pin
(`encoders/__init__.py`). Jina memakai `trust_remote_code` dengan
`code_revision` yang juga di-pin.

## Menjalankan di GPU (script)

Padanan `bash scripts/run_eval.sh nq_open retro` untuk eksperimen ini, tanpa Docker:

```bash
bash scripts/run_experiment.sh <its|uniqa|nq_open> <naive_minilm|late_minilm|naive_jina|late_jina|all>

bash scripts/run_experiment.sh nq_open late_jina            # index + QA RETRO & PipeRAG di cuda
bash scripts/run_experiment.sh nq_open all                  # keempat varian
STAGE=retrieval bash scripts/run_experiment.sh its all      # tanpa model.ckpt: recall/MRR/nDCG saja
LIMIT=20 bash scripts/run_experiment.sh uniqa late_jina     # smoke test
DETACH=1 bash scripts/run_experiment.sh nq_open all         # background; log di OUTPUT/experiment.log
```

Variabel lingkungan: `STAGE` (`all`, `index`, `evaluate`, `retrieval`,
`perplexity`), `DEVICE` (default `cuda`; juga `cuda:1`, `cpu`), `GENERATORS`
(`retro`, `piperag`), `LIMIT`, `FORCE=1`, `OUTPUT` (default
`artifacts/benchmarks/<dataset>_late_chunking`) dan `CONFIG` (default
`configs/experiments/<dataset>_late_chunking.yaml`). Script memeriksa GPU,
`faiss`/`einops`, dan `model.ckpt` sebelum mulai. Indeks yang sudah dibangun
dilewati (fingerprint), jadi menjalankan varian satu per satu tidak mengulang
indeks varian lain.

## Menjalankan (CLI langsung)

```bash
CFG=configs/experiments/its_late_chunking.yaml
OUT=artifacts/benchmarks/its_late_chunking

# 1. Indeks: chunk T5 dibuat sekali, lalu satu indeks FAISS per varian
uv run --no-sync python -m rag_benchmark.techniques.experiment index --config $CFG

# 2a. Retrieval saja (tanpa checkpoint RETRO): recall@k / MRR / nDCG@10
uv run --no-sync python -m rag_benchmark.techniques.experiment evaluate --config $CFG --output $OUT --retrieval-only

# 2b. QA RETRO + PipeRAG (butuh model.ckpt di retro.model_dir)
uv run --no-sync python -m rag_benchmark.techniques.experiment evaluate --config $CFG --output $OUT

# 3. Perplexity (setel experiment.paper: true, lalu jalankan index lagi)
uv run --no-sync python -m rag_benchmark.techniques.experiment perplexity --config $CFG --output $OUT

# Replikasi BEIR dari makalah (jina-v2-small, chunk 256 token)
uv run --no-sync python -m rag_benchmark.techniques.experiment beir --task scifact --task nfcorpus \
  --output artifacts/experiment/runs/beir
```

Opsi umum: `--variants late_jina,naive_jina`, `--generators piperag`,
`--limit 20` (smoke test), dan `--force` (bangun ulang indeks).

Keluaran per teknik (`{generator}_{varian}`, misalnya `piperag_late_jina` atau
`retrieval_late_minilm`) memakai format yang sama dengan runner vendor:
`predictions.jsonl`, `metrics.json`, `config.json`, `manifest.json`, ditambah
`raw_{collection}.jsonl` (seluruh ranking chunk) dan `leaderboard.csv` di
folder output.

## Varian default

| Varian | Encoder | Embedding chunk | Makro / overlap |
|---|---|---|---|
| `naive_minilm` | all-MiniLM-L6-v2 | chunk 64 token di-decode, di-embed sendiri (= upstream) | – |
| `late_minilm` | all-MiniLM-L6-v2 | late chunking | 512 / 128 |
| `naive_jina` | jina-embeddings-v2-small-en | naive | – |
| `late_jina` | jina-embeddings-v2-small-en | late chunking | 8192 / 256 |

Chunk RETRO tetap 64 token T5, karena itulah yang dikunci oleh checkpoint.
Late chunking memetakan setiap chunk T5 ke token encoder lewat offset karakter
(`late_chunking/alignment.py`):

- `[CLS]` dan prefiks instruksi masuk ke chunk pertama, `[SEP]` ke chunk
  terakhir, sesuai repo referensi.
- Dokumen yang lebih panjang dari makro di-embed per jendela dengan overlap
  (long late chunking).
- Chunk tanpa token encoder memakai embedding naive dan dicatat di manifest
  (`fallback_chunks`).

Encoder kueri selalu naive, sama seperti di makalah.

**Unit retrieval:** evidence adalah kemunculan pertama setiap dokumen dalam
ranking chunk (top-`export_neighbours`), sama dengan protokol makalah. Runner
vendor menghitung recall/nDCG di level chunk (dokumen bisa muncul ganda). Jadi
bandingkan varian eksperimen satu sama lain, terutama terhadap `naive_minilm`.
Generator tetap memakai 2 chunk teratas sebagai tetangga.

## Hasil

### Replikasi BEIR (nDCG@10, jina-v2-small, chunk 256 token, CPU)

| Dataset | Naive | Late | Referensi repo (naive / late) |
|---|---|---|---|
| SciFact | 64.20 | 66.10 | 64.20 / 66.10 |
| NFCorpus | 23.66 | 30.04 | 23.46 / 29.98 |

Keluaran: `artifacts/experiment/runs/beir/beir.json`.

<!-- ITS_RESULTS -->

## Tes

```bash
bash src/rag_benchmark/techniques/experiment/tools/make_golden.sh   # sekali; membangun venv legacy + golden set
.venv/bin/python -m pytest -q src/rag_benchmark/techniques/experiment/tests
```

- `test_equivalence.py` — G1–G5: hasil port vs kode vendor di transformers 4.21.
- `test_late_chunking.py` — kesamaan dengan fungsi repo referensi
  (`tests/reference_late_chunking.py`, Apache-2.0), invarian alignment dan
  embedder, ALiBi Jina, dan contoh Berlin dari README repo.
  `EXPERIMENT_SKIP_BERLIN=1` melewati tes yang mengunduh jina-v2-base.

## Batasan

- Mode perplexity `stale_dynamic_nprobe` dan pengukuran latency ONNX/`faiss_server`
  tidak di-port, karena butuh profil performa GPU upstream. Untuk itu tetap
  gunakan runner vendor.
- Jina-v2 mengalokasikan buffer ALiBi n×n. Encoder memulai dari n=512 dan
  memperbesarnya bila perlu; outputnya identik (sudah diuji). Pada GPU 16 GB,
  jendela 8192 token tetap butuh memori atensi sebesar O(n²).
