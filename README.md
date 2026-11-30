# DiLLeMa RAG Benchmark

Matriks RETRO/PipeRAG tersedia pada ITS dan UniQA:

- `dillema`: pipeline RAG dokumen yang sudah ada.
- `retro`: checkpoint RETRO, `qa/generate_answer_using_faiss.py --use-stale 0`.
- `piperag`: checkpoint yang sama, `--use-stale 1`, plus perplexity/latency
  stale dan `nprobe` dinamis dari performance model upstream.

RETRO dan PipeRAG adalah pasangan terkontrol. Perbandingan DiLLeMa dengan
RETRO/PipeRAG ditandai sebagai perbandingan lintas model.

## Arsitektur RETRO/PipeRAG

Kode upstream [`amazon-science/piperag@b6eb158`](https://github.com/amazon-science/piperag)
di-copy apa adanya ke `src/rag_benchmark/techniques/piperag/` (alur asli `src → qa → inference`).
Folder yang sama berisi glue DiLLeMa untuk RETRO dan PipeRAG (`runner.py`,
`config.py`, dan lain-lain), dan checkpoint RETRO di `data/model/`.
Hanya patch minimal yang tercatat di
[`PATCHES.md`](src/rag_benchmark/techniques/piperag/PATCHES.md) (P1–P7) yang
diterapkan untuk input domain ITS/UniQA, penggunaan GPU 16 GB, serta perbaikan
runtime retrieval dan inisialisasi hasil evaluasi.
Patch itu tidak menambah komentar di kode upstream.
`PROVENANCE.json` menyimpan SHA-256 upstream dan vendor setiap file; tes dan
`doctor` gagal jika ada perubahan yang tidak terdaftar.

```text
benchmark host (uv, Python 3.11)
  └─ techniques/piperag/runner.py ── docker compose run --rm piperag ──▶  $WORKSPACE=/workspace
       (ekspor dokumen/pertanyaan,                                        ├─ src/data/*   index IVF,PQ
        baca output upstream,                                             ├─ qa/*         QA (PyTorch generate)
        gabung referensi & metrik)                                        ├─ src/*        perplexity
                                                                          └─ inference/*  ONNX + faiss_server latency
```

## Prasyarat

- Linux, Docker Compose, NVIDIA driver 580+, dan NVIDIA Container Toolkit.
- Python 3.11–3.12 dan `uv` untuk CLI benchmark host.
- Checkpoint RETRO `model.ckpt` di `src/rag_benchmark/techniques/piperag/data/model/` (disediakan manual;
  `retro.json` upstream sudah ada di sana).

## Setup dan menjalankan

```bash
cp .env.example .env
bash scripts/setup_ubuntu.sh
docker compose build piperag
uv run --no-sync python -m rag_benchmark doctor --config configs/experiments/its.yaml
uv run --no-sync python -m rag_benchmark benchmark   --config configs/experiments/its.yaml --stage all --output artifacts/benchmarks/its
```

Stage `index` menjalankan script index upstream per koleksi. Stage `evaluate`
menjalankan QA upstream, lalu perplexity, profil performa, dan latency upstream
untuk Pareto. Lihat [RUN.md](RUN.md) untuk detail dan batas memori GPU.
Gunakan stage `paper` untuk melanjutkan perplexity/latency ketika hasil QA
seluruh teknik terpilih sudah tersedia di direktori output yang sama.

## Dataset tambahan: NQ-open, C4 realnewslike, Wikipedia

| Dataset | Task | Metrik utama | Config |
|---|---|---|---|
| NQ-open dev (3.610 pertanyaan) | `qa` | `answer_contains`, `short_answer_em/f1`, EM, F1 | `configs/experiments/nq_open.yaml` |
| C4 `realnewslike` | `lm` | perplexity, bits-per-byte | `configs/experiments/c4_realnewslike.yaml` |
| Wikipedia `20231101.en` | `lm` | perplexity, bits-per-byte | `configs/experiments/wikipedia_en.yaml` |

Unduh data ke `dataset/` (pengaturan di `configs/datasets.yaml`):

```bash
uv run --no-sync --with "pyarrow>=17,<22" --with hf_xet python scripts/download_datasets.py --dataset all
```

Jalankan satu teknik pada satu dataset:

```bash
bash scripts/run_eval.sh nq_open dillema
bash scripts/run_eval.sh nq_open retro
bash scripts/run_eval.sh nq_open piperag
```

Ganti `nq_open` dengan `c4_realnewslike` atau `wikipedia_en` untuk perplexity.
Detail dan keterbatasannya ada di [RUN.md](RUN.md#dataset-tambahan).

## Output

Setiap teknik menghasilkan `predictions.jsonl`, `metrics.json` (termasuk
`upstream_na_quality` dari `qa/eval_na_quality.py`), `config.json`, dan
`manifest.json`. `paper/` berisi `pareto.{json,csv,png}` serta DataFrame
perplexity/latency mentah upstream.

## Verifikasi

```bash
uv run --no-sync pytest
```

Tes host tidak memerlukan GPU atau Docker; mereka memeriksa batas vendor
(provenance), kesetaraan patch P2/P3, dan perintah yang dibangkitkan runner.
Angka kualitas, perplexity, dan latency harus dijalankan pada mesin GPU dan
adalah hasil hardware lokal, bukan reproduksi absolut paper PipeRAG.

Lihat [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) untuk atribusi.
