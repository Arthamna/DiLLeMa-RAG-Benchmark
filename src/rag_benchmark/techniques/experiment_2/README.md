# experiment_2 — RETRO-ICL

Retrieval gaya RETRO (chunk T5 64 token + 1 lanjutan, MiniLM, FAISS IVF-PQ, k
tetangga, tanpa staleness) yang hasilnya dikirim sebagai teks konteks ke
generator instruct DiLLeMa yang bisa diganti. Desain, keputusan, dan kriteria
keberhasilan ada di [PLAN.md](PLAN.md). Folder ini dimulai sebagai salinan
`techniques/experiment/` (README dan PLAN lama ada di sana). Port RETRO
(`piperag_modern/`, [PORT.md](PORT.md)) dan late chunking tetap ada, dan
dipakai untuk indexing.

## Kode baru

| File | Isi |
|---|---|
| `icl/retriever.py` | `RetroChunkRetriever`: kueri RETRO → embedding → FAISS top-k, dengan waktu per tahap |
| `icl/context.py` | `ContextPacker`: chunk + lanjutan → teks asli lewat offset karakter T5 (tanpa `<unk>`), format `Source: …` seperti DiLLeMa |
| `icl/pipeline.py` | `RetroICLPipeline`: `base_prompt` DiLLeMa → `runtime.generate_prompt`; ablasi reranker opsional |
| `runner.py` | `run_evaluate_icl()`: satu teknik per (variant, k), output sama dengan run lain |
| `analysis.py` | Paired bootstrap rasio BLEU, CI selisih F1 dan `answer_contains`, p50 dan Wilcoxon latency, keputusan lulus atau gagal (§6) |
| `cli.py` | `evaluate --generators retro_icl --generator-profile … --k …`, `analyze` |
| `tests/test_icl.py` | 15 test unit (tanpa LLM dan tanpa checkpoint RETRO) |

Perubahan di luar folder ini:

- `shared/config.py`: env `RAG_GENERATOR_PROFILE` menimpa `generator.active`.
  Ini untuk B3, yaitu DiLLeMa dengan `qwen_small`.
- `configs/experiments/{its,uniqa,nq_open}.yaml`: tambahan profil
  `qwen_small` (`HF_MODEL_NAME_SMALL`, `quantization: none`). Profil `qwen`
  tidak berubah, jadi fingerprint B1 tetap sama.
- `configs/experiments/{its,uniqa,nq_open}_retro_icl.yaml`: config RETRO-ICL.
  Profil generator dibaca dari config DiLLeMa (`generator_config:`), jadi
  `model_fingerprint` dijamin sama.

## Menjalankan di VPS

Env yang harus ada: `HF_MODEL_NAME` (model utama, sama dengan run DiLLeMa),
`HF_QUANTIZATION` (bila dipakai di run DiLLeMa), dan `HF_MODEL_NAME_SMALL`
(path snapshot Qwen instruct ~0,5B). Semua perintah dijalankan dari root
repo.

**0. Index** (dipakai bersama `experiment/`; dilewati bila sudah mutakhir):

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 index --config configs/experiments/its_retro_icl.yaml --variants naive_minilm
```

**1. Smoke test** (tahap 3; jawaban harus pendek dan berbahasa sesuai soal):

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 evaluate --config configs/experiments/its_retro_icl.yaml --output artifacts/experiment_2/smoke/its --variants naive_minilm --k 2 --limit 20
```

**2. M1 + A1** (profil utama, k = 2, 4, 8):

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 evaluate --config configs/experiments/its_retro_icl.yaml --output artifacts/experiment_2/its --variants naive_minilm
```

**3. A4** (Qwen ~0,5B, k = 2):

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 evaluate --config configs/experiments/its_retro_icl.yaml --output artifacts/experiment_2/its --variants naive_minilm --generator-profile qwen_small --k 2
```

**4. B1 dan B3** (DiLLeMa dengan model utama, lalu dengan `qwen_small`).
Pakai folder output terpisah, karena nama tekniknya sama-sama `dillema`:

```bash
uv run --no-sync python -m rag_benchmark benchmark --config configs/experiments/its.yaml --techniques dillema --stage evaluate --output artifacts/experiment_2/its_dillema
```

```bash
RAG_GENERATOR_PROFILE=qwen_small uv run --no-sync python -m rag_benchmark benchmark --config configs/experiments/its.yaml --techniques dillema --stage evaluate --output artifacts/experiment_2/its_dillema_qwen_small
```

**5. A2 / A3** (opsional): salin `its_retro_icl.yaml`, lalu ubah
`retro_icl.rerank: true` atau `query_mode: question`. Nama teknik mendapat
sufiks `_rerank40` atau `_qquestion`, jadi bisa ditulis ke folder output yang
sama.

**6. Uji ambang** (§6: batas bawah CI 95% rasio BLEU ≥ 0,9 dan p50 lebih
rendah):

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 analyze --baseline artifacts/experiment_2/its_dillema/dillema --candidate artifacts/experiment_2/its/retro_icl_k2_naive_minilm --output artifacts/experiment_2/its/analysis_M1_vs_B1.json
```

```bash
uv run --no-sync python -m rag_benchmark.techniques.experiment_2 analyze --baseline artifacts/experiment_2/its_dillema_qwen_small/dillema --candidate artifacts/experiment_2/its/retro_icl_k2_naive_minilm__qwen_small --output artifacts/experiment_2/its/analysis_A4_vs_B3.json
```

Ulangi dengan `uniqa` dan `nq_open`. Grup yang dinilai sama dengan
`metrics.json`: `its`; `uniqa_en` dan `uniqa_it`; `nq_open` dan
`answer_in_corpus`. Periksa `same_generator_fingerprint: true` di laporan.
Kalau nilainya `false`, berarti env model berbeda antara dua run.

**Test:**

```bash
uv run --no-sync python -m pytest -q src/rag_benchmark/techniques/experiment_2/tests/test_icl.py
```

## Definisi latency

`latency_ms` = embedding kueri + pencarian FAISS + (rerank) + pengemasan
konteks + generasi. Pencarian ekspor 100 tetangga (untuk recall@k, MRR, dan
nDCG) tidak dihitung, sama seperti ekspor pada run RETRO.

Latency DiLLeMa = retrieval + rerank + generasi; pengemasan konteksnya tidak
diukur. Jadi angka RETRO-ICL sedikit lebih konservatif. `warmup: 0` mengikuti
DiLLeMa, yang juga tanpa warm-up. Soal pertama memuat encoder, jadi lihat
p50, karena p50 itulah yang menjadi ambang.
