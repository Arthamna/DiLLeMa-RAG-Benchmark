# DiLLeMa RAG Benchmark

Branch `feat/old-90` juga menyediakan preset **DiLLeMa, BGE-M3, Self-RAG,
dan RankZephyr**: 10 varian, split `test`, 40 kandidat retrieval, dan output
maksimum 128 token. Setup, smoke test GPU, full run ITS/UniQA, serta command
per keluarga tersedia di [Runbook empat teknik](RUN.md#dillema-bge-m3-self-rag-dan-rankzephyr-pada-featold-90).
Preset ini tidak membutuhkan Java atau layanan Docker RETRO/PipeRAG.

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
[`PATCHES.md`](src/rag_benchmark/techniques/piperag/PATCHES.md) (P1–P6) yang
diterapkan, untuk dua tujuan: input domain ITS/UniQA, dan muat di GPU 16 GB.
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
