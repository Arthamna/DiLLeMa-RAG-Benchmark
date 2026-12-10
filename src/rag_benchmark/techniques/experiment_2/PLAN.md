# Rencana: RETRO-ICL — retrieval gaya RETRO + generator instruct yang bisa diganti

> Folder ini dimulai sebagai salinan byte-identik `techniques/experiment/`
> (diperiksa dengan `diff -rq -x __pycache__`). Rencana lama (late chunking)
> tetap ada di `techniques/experiment/PLAN.md`.

## Status implementasi (2026-12-10)

| Tahap | Status |
|---|---|
| 0 | Belum: jalankan B1 dan B2 di VPS (perintah ada di [README.md](README.md)) |
| 1 | **Kode selesai.** Pada index ITS *smoke* lokal (3 soal), chunk id RETRO-ICL = ekspor RETRO; kriteria 50 soal diuji di VPS |
| 2 | **Kode selesai.** Test: teks = substring dokumen asli, tanpa `<unk>`, dan karakter yang hilang di decode T5 (`{`) tetap ada |
| 3 | **Kode selesai.** End-to-end diuji dengan runtime palsu; smoke dengan Qwen asli dijalankan di VPS |
| 4–6 | Siap dijalankan: `analyze` menerapkan ambang §6 |

Penyimpangan dari rencana di bawah:

- Profil kedua untuk DiLLeMa (B3) dipilih lewat env `RAG_GENERATOR_PROFILE`
  (perubahan kecil di `shared/config.py`), bukan flag CLI benchmark. Flag
  `--generator-profile` hanya ada di `experiment_2`.
- Config RETRO-ICL tidak menyalin blok `generator:`. Blok itu dibaca dari
  config DiLLeMa (`generator_config: its.yaml`), agar fingerprint generator
  dijamin identik.
- Konteks yang di-decode dengan `skip_special_tokens` tidak menampilkan
  `<unk>`; karakternya hilang. `context_unk` karena itu selalu 0. Yang menjadi
  indikator adalah `context_sources` (`offsets` vs `decode*`).

## 0. Klaim yang ingin dibuktikan

> Retrieval ringan bergaya **RETRO** yang memakai generator instruct yang
> bisa diganti **mendekati kualitas DiLLeMa** (BLEU raw/content, token F1)
> dengan **latency lebih rendah**.

**Bukan** PipeRAG: tidak ada kueri basi (`staleness_offset = 0`), tidak ada
performance model, dan tidak ada nprobe dinamis.

### Dasar empiris (alasan rencana ini dibuat)

| Teknik (ITS, `id`) | BLEU raw | BLEU content | Token F1 | Recall@1 | Latency rata-rata |
|---|---|---|---|---|---|
| DiLLeMa | 3.21 | 3.05 | 0.173 | 0.754 | 3414 ms |
| RETRO | 1.55 | 0.57 | 0.044 | 0.580 | 1166 ms |
| PipeRAG | 0.30 | 0.23 | 0.030 | 0.580 | 1180 ms |

Temuan dari kode dan dari 10 prediksi NQ:

1. **Masalahnya ada di generator, bukan retrieval.**
   - Decoder RETRO adalah LM dasar berbahasa Inggris tanpa instruction tuning
     (tokenizer T5).
   - Pada 10 contoh NQ, 0 dari 10 jawaban memuat jawaban yang benar, padahal
     `source_recall@10 = 1.0` pada 7 dari 9 soal.
2. **EOS diblokir.** `min_len = max_len = 128`, jadi model selalu menulis
   64 token (`experiment/piperag_modern/qa.py`, `QASettings`).
3. **Memotong keluaran saja tidak cukup.** Dengan `short_answer()`, BLEU pada
   10 contoh naik 0.108 → 0.315 dengan 0/10 jawaban benar. Itu hanya
   kebetulan kata yang sama, bukan perbaikan.
4. **Pipelining PipeRAG tidak berguna pada QA.** Latency PipeRAG ≈ RETRO.
   Dengan 64 token baru, hanya ada satu blok generasi, jadi tidak ada
   retrieval yang bisa disembunyikan.

Kesimpulannya: pertahankan sisi **retrieval** RETRO, dan ganti sisi
**pembacaan konteks** (chunked cross-attention) dengan prompt in-context ke
LLM instruct. Ini pola In-Context RALM (Ram dkk., 2023, arXiv:2302.00083).

## 1. Apa yang tetap RETRO, apa yang diganti

| Komponen | RETRO (`experiment/`) | RETRO-ICL (folder ini) |
|---|---|---|
| Chunking | Token T5, chunk 64, 1 chunk lanjutan | **sama** (index dipakai ulang) |
| Encoder | MiniLM (`all-MiniLM-L6-v2`), opsional Jina | **sama** |
| Index | FAISS `IVF{nlist},PQ64`, `nprobe 16` | **sama** |
| Kueri | 64 token prompt `Question: … Answer:` yang di-decode | **sama**; ablasi: pertanyaan mentah |
| Tetangga | k = 2, masing-masing chunk + lanjutan (128 token) | k = 2 (default), ablasi k ∈ {2, 4, 8} |
| Staleness | 0 (RETRO) / 64 (PipeRAG) | **0** |
| Cara konteks masuk | Encoder RETRO → chunked cross-attention | **Teks di prompt** |
| Generator | Decoder RETRO (~0,4–0,5B, base LM) | **Runtime DiLLeMa** (`LocalLLM` / `OpenAICompatibleLLM`), bisa diganti: profil `qwen` (utama, default DiLLeMa) dan `qwen_small` (Qwen instruct ~0,5B) |
| Prompt | `Question: … \n Answer:` + padding | **`dillema.generation.base_prompt`** (identik dengan DiLLeMa) |
| Panjang keluaran | Tepat 64 token, EOS diblokir | `max_tokens` dari profil generator (128), berhenti di EOS |
| Reranker | tidak ada | **tidak ada** (default); ablasi: bge-reranker-v2-m3 |

Prompt dan generator **disamakan dengan DiLLeMa**. Satu-satunya variabel
yang berbeda adalah **retrieval dan pengemasan konteks**. Inilah syarat agar
selisih BLEU dan latency boleh disebut efek retrieval.

## 2. Desain modul

Semua file baru ada di `techniques/experiment_2/`. Kode salinan
(`piperag_modern/`, `encoders/`, `late_chunking/`) dipakai ulang untuk
indexing. Decoder RETRO tidak dipanggil.

```
experiment_2/
  PLAN.md                 (file ini)
  config.py               + blok `retro_icl:` (k, query_mode, context_source, rerank)
  icl/
    __init__.py
    retriever.py          RetroChunkRetriever: kueri → chunk id + latency per tahap
    context.py            chunk id → teks (rentang karakter asli) → string konteks
    pipeline.py           RetroICLPipeline (protokol Technique: answer())
  runner.py               + run_evaluate_icl(): retrieval → generasi → evaluate_questions
  cli.py                  + generator `retro_icl`
  tests/
    test_icl_retriever.py chunk id identik dengan ekspor RETRO untuk kueri yang sama
    test_icl_context.py   rentang karakter, tanpa `<unk>`, urutan dan label sumber
    test_icl_pipeline.py  runtime palsu: prompt == base_prompt(question, context)
```

### 2.1 `icl/retriever.py`

- Membuka index yang sama dengan run RETRO (`{collection}/qa/{variant}/`,
  `index-manifest.json`). Tidak ada index baru, jadi `corpus_fingerprint`
  sama.
- Kueri (default) memakai kode RETRO yang sudah ada:
  `t5.decode(build_prompt(t5, question)[0], skip_special_tokens=True)`.
- `index.search(encoder.encode_queries([query]), k)`, dengan
  `nprobe = cfg.nprobe`.
- Mengembalikan `chunk_ids`, `distances`, dan diagnostik
  `embedding_latency_ms` serta `search_latency_ms`. Kunci-kunci ini sudah
  dikenali `shared/metrics.py::score_group`.
- Tetangga = chunk `i` + `CONTINUATION_CHUNKS` (1) chunk berikutnya **dalam
  dokumen yang sama** (`chunk2seq`). Ini setara dengan
  `neighbour_tokens_from_ids` dengan `staleness_offset = 0`.

### 2.2 `icl/context.py`

- **Masalah:** men-decode token T5 kembali ke teks bisa menghasilkan `<unk>`
  (terlihat di prediksi NQ: "`<unk>`ngland").
- **Solusi:** ambil teks asli lewat offset karakter. Pakai
  `late_chunking/alignment.py::t5_chunk_spans` pada teks dokumen
  (`docs.jsonl`), lalu potong `text[start:end]` dari rentang chunk `i`
  sampai chunk lanjutan terakhir.
- Fallback: `t5.decode(..., skip_special_tokens=True)` bila rentang kosong.
  Catat `context_source = "decode"` di diagnostik.
- Format, disamakan dengan `dillema/augmentation.py::pack_parent_pages`:
  ```
  Source: {title}
  {teks tetangga}

  ---

  Source: {title}
  ...
  ```
- Tetangga dari dokumen yang sama dan berurutan digabung agar tidak ada teks
  ganda.
- Batas panjang konteks dicatat (`context_chars`, `context_tokens` dari
  tokenizer generator). Tidak dipotong diam-diam; `max_input_tokens` runtime
  yang menjadi batas akhir.

### 2.3 `icl/pipeline.py`

```python
class RetroICLPipeline:
    name = "retro_icl"
    def answer(self, collection, question) -> TechniqueResult:
        retrieved = self.retriever.retrieve(collection, question)   # latency diukur
        context   = self.packer.pack(collection, retrieved)
        t0 = perf_counter()
        prediction = DiLLeMaGenerator(self.runtime).generate(question, context.text) if context.text else ""
        ...
        diagnostics = {embedding_latency_ms, search_latency_ms, context_latency_ms,
                       generation_latency_ms, k, query_mode, context_source,
                       context_tokens, relevant_ranks (dari evaluator), ...}
```

- `latency_ms` = embedding + search + context + generation. Penjumlahannya
  sama dengan cara DiLLeMa (`dillema/runner.py`: retrieval + rerank +
  generation), jadi kedua angka bisa dibandingkan.
- Retrieval dan generasi berjalan dalam satu proses tanpa tahap terpisah.
  MiniLM dan FAISS ringan, jadi tidak perlu membebaskan memori GPU di
  antaranya. Bila memakai Jina dan GPU kecil, gunakan pola bertahap seperti
  DiLLeMa: ambil semua retrieval dulu, lalu generasi.

### 2.4 `runner.py` dan `cli.py`

- Generator baru `retro_icl`. Nama teknik: `retro_icl_k{k}_{variant}`,
  misalnya `retro_icl_k2_naive_minilm`.
- Runtime dibuat dengan fungsi yang sama dengan DiLLeMa (`_evaluation_runtime`
  / profil `generator.active` di YAML). Dengan begitu model, kuantisasi
  (default `4bit`), `max_tokens`, dan `temperature` identik.
- Output memakai format yang sama (`predictions.jsonl`, `metrics.json`,
  `config.json`, `manifest.json`, `leaderboard.csv`), agar
  `shared/comparison.py` dan notebook bisa langsung membaca.
- `decoding_config` dan `model_fingerprint` diambil dari runtime, sehingga
  run DiLLeMa dan RETRO-ICL bisa dicek otomatis memakai generator yang sama.
- **Flag CLI baru `--generator-profile NAME`.** Menimpa `generator.active`
  dari YAML tanpa menyunting file. Nama profil masuk ke nama teknik:
  `retro_icl_k2_naive_minilm` (profil utama, tanpa sufiks) dan
  `retro_icl_k2_naive_minilm__qwen_small`. Flag yang sama diteruskan ke run
  DiLLeMa pembanding (lihat B3 di §3) agar keduanya memakai satu jalur
  konfigurasi.
- **Satu model per proses.** Profil kedua dijalankan sebagai proses
  terpisah, bukan dimuat bersamaan, agar memori GPU dan latency tidak saling
  memengaruhi.

### 2.5 Konfigurasi

Tambahkan ke YAML eksperimen yang sudah ada (`configs/experiments/its.yaml`,
`uniqa.yaml`, `nq_open.yaml`) atau buat `*_retro_icl.yaml`:

```yaml
experiment:
  generators: [retro_icl]
  variants: [{name: naive_minilm, encoder: minilm, chunking: naive}]
retro_icl:
  k: [2, 4, 8]             # satu teknik per nilai
  query_mode: retro_prompt # retro_prompt | question
  context_source: offsets  # offsets | decode
  rerank: false            # ablasi: true = bge-reranker-v2-m3 atas 40 kandidat
generator:
  active: qwen             # utama: default DiLLeMa (HF_MODEL_NAME dari env)
  profiles:
    qwen: { ... }          # tidak diubah, sama dengan run DiLLeMa sebelumnya
    qwen_small:            # kedua: ablasi A4 dan pembanding B3
      backend: huggingface
      model_env: HF_MODEL_NAME_SMALL   # path absolut snapshot HF Qwen instruct ~0,5B
      quantization: none               # 0,5B muat penuh; 4-bit justru bisa memperlambat model kecil
      trust_remote_code: false
      max_input_tokens: 4096
      temperature: 0
      max_tokens: 128                  # sama dengan profil utama
```

Catatan profil kedua:

- `GenerationSpec.from_dict` (`shared/config.py`) sudah mendukung
  `model_env` dan `quantization` per profil. Satu-satunya perubahan di
  `shared/` adalah env `RAG_GENERATOR_PROFILE` (untuk B3).
- Contoh model: `Qwen/Qwen2.5-0.5B-Instruct`. Sebaiknya dari keluarga yang
  sama dengan model utama, agar perbedaannya terutama ukuran, bukan resep
  pelatihan.
- `LocalLLM._load` tidak menetapkan `torch_dtype`. Tanpa kuantisasi, model
  dimuat dalam fp32. Catat dtype yang dipakai di `config.json`. Bila nanti
  diubah ke bf16/fp16, ubah untuk kedua profil, bukan salah satu.

## 3. Matriks eksperimen

| ID | Teknik | Tujuan |
|---|---|---|
| B1 | DiLLeMa (hasil yang ada) | Batas atas kualitas, latency acuan |
| B2 | RETRO (hasil yang ada) | Batas bawah, latency acuan |
| **M1** | **RETRO-ICL k=2, MiniLM, tanpa reranker** | **Klaim utama** |
| A1 | RETRO-ICL k=4, k=8 | Kurva kualitas ↔ latency menurut ukuran konteks |
| A2 | RETRO-ICL + reranker | Berapa kualitas yang dibeli reranker, dan dengan latency berapa |
| A3 | RETRO-ICL `query_mode=question` | Apakah format kueri RETRO merugikan |
| A4 | RETRO-ICL k=2 dengan `qwen_small` (Qwen instruct ~0,5B) | **Bukti generator bisa diganti**; ukuran sebanding decoder RETRO |
| B3 | DiLLeMa dengan `qwen_small` | Pembanding A4 dengan model yang sama |
| A5 | RETRO-ICL `late_jina` | Opsional, menyambung eksperimen late chunking |

Cara membaca A4 dan B3:

- **A4 vs B2 (RETRO):** ukuran generator kira-kira sama (~0,5B). Selisihnya
  menunjukkan efek mengganti cross-attention RETRO dengan model instruct yang
  membaca konteks di prompt. Ini juga menguji latency: apakah RETRO-ICL
  dengan model sekecil RETRO tetap secepat RETRO?
- **A4 vs B3:** generator identik (`qwen_small`), jadi selisihnya adalah efek
  retrieval (RETRO-ICL vs DiLLeMa), sama seperti M1 vs B1 pada model utama.
- **Klaim "bisa diganti" didukung** bila arah hasilnya konsisten di kedua
  ukuran model. Ukurannya: tanda selisih kualitas M1−B1 sama dengan A4−B3,
  dan latency RETRO-ICL lebih rendah dari DiLLeMa di kedua ukuran.

Dataset: ITS, UniQA, NQ-open (`answer_in_corpus` dan semua soal), dengan
split `test` yang sama dengan run sebelumnya.

## 4. Metrik dan uji

- **Kualitas:** BLEU raw, BLEU content (sacreBLEU 0–100, `tok:13a`), token F1,
  EM, `answer_contains`, dan versi `short_answer`.
- **Retrieval:** recall@1/5/10, MRR@10, nDCG@10. Untuk M1, recall@k pada
  k = 2 adalah yang benar-benar dilihat generator, jadi laporkan terpisah dari
  recall@10 hasil ekspor.
- **Latency:** mean, p50, p95, ditambah rincian per tahap (embedding, search,
  context, rerank, generation). Setiap run dimulai dengan warm-up beberapa
  soal yang tidak dihitung. Satu GPU yang sama, batch 1, tanpa proses lain.
- **Uji statistik** (per dataset):
  - BLEU / token F1: *paired bootstrap resampling* atas soal (1000 sampel),
    interval kepercayaan 95% untuk selisih M1 − B1.
  - Latency: Wilcoxon signed-rank per soal, M1 vs B1.
- **Kriteria keberhasilan:** ditetapkan **sebelum** run penuh (lihat §6).

## 5. Tahapan dan kriteria selesai

| Tahap | Pekerjaan | Selesai bila |
|---|---|---|
| 0 | Reproduksi B1 dan B2 pada ITS `--limit 50` di mesin ini | Angka dalam ±toleransi run lama; rincian latency DiLLeMa tercatat |
| 1 | `icl/retriever.py` + test | Chunk id = ekspor RETRO (`retrieved_chunk_ids`) untuk 50 soal |
| 2 | `icl/context.py` + test | 0 `<unk>` di konteks; rentang cocok dengan teks asli |
| 3 | `icl/pipeline.py`, runner, CLI | Smoke `--limit 20` dengan Qwen asli menghasilkan jawaban pendek berbahasa sesuai soal |
| 4 | M1 penuh di ITS, UniQA, NQ | `metrics.json` + leaderboard; perbandingan dengan B1/B2 |
| 5 | Ablasi A1–A3 dengan profil utama | Tabel dan kurva kualitas ↔ latency |
| 5b | Unduh Qwen instruct ~0,5B, set `HF_MODEL_NAME_SMALL`; smoke `--limit 20` dengan `--generator-profile qwen_small` | Jawaban pendek, berbahasa sesuai soal; `model_fingerprint` berbeda dari profil utama |
| 5c | A4 dan B3 penuh di ITS, UniQA, NQ | Tabel 2×2: {RETRO-ICL, DiLLeMa} × {qwen, qwen_small}, ditambah B2 |
| 6 | Analisis | Bootstrap CI, Wilcoxon, contoh kualitatif (benar, salah, retrieval gagal) |

Perkiraan perintah setelah implementasi:

```bash
python -m rag_benchmark.techniques.experiment_2 evaluate --config configs/experiments/its.yaml --output artifacts/experiment_2/its --generators retro_icl --variants naive_minilm --limit 20
```

```bash
python -m rag_benchmark.techniques.experiment_2 evaluate --config configs/experiments/its.yaml --output artifacts/experiment_2/its --generators retro_icl --variants naive_minilm --generator-profile qwen_small --limit 20
```

## 6. Keputusan yang masih terbuka (perlu jawaban pemilik riset)

1. ~~Ambang "mendekati DiLLeMa"~~  **Diputuskan:** batas bawah CI 95% dari
   BLEU(M1)/BLEU(B1) ≥ 0,9, dan latency p50 M1 < B1.
2. ~~Generator kedua~~ **Diputuskan:** Qwen instruct ~0,5B (profil
   `qwen_small`), untuk A4 dan B3. Ini bukan generator untuk RETRO. Decoder
   RETRO bawaan tidak cocok untuk peran ini: tidak di-instruction-tune, tidak
   membaca konteks di prompt, dan hasilnya sudah ada sebagai B2.
   - Masih terbuka: checkpoint persisnya (misalnya
     `Qwen/Qwen2.5-0.5B-Instruct`, atau varian ~0,5B dari keluarga yang sama
     dengan model utama), diset lewat `HF_MODEL_NAME_SMALL`.
3. ~~Generator utama~~ **Diputuskan:** mengikuti default DiLLeMa (sudah
   diset di env, profil `qwen`).

## 7. Risiko dan batasan yang sudah diketahui

- **Bahasa.** Encoder MiniLM dilatih pada data bahasa Inggris; ITS dan UniQA
  berbahasa Indonesia. Recall@1 RETRO di ITS (0,58) sudah di bawah DiLLeMa
  (0,75, e5 multilingual + reranker). Kalau M1 kalah, kemungkinan besar
  penyebabnya encoder, bukan konsep RETRO-ICL. A2 dan A5 menguji ini.
- **Konteks pendek.** k = 2 × 128 token T5 bisa terlalu sedikit untuk
  jawaban ITS yang panjang (~27 kata). A1 mengukur trade-off ini.
- **BLEU tetap rendah untuk semua teknik** (DiLLeMa pun hanya ~3 di ITS dan
  ~0,3 di NQ). Laporkan token F1 dan `answer_contains` di samping BLEU, agar
  klaim tidak bergantung pada satu metrik yang tidak stabil.
- **Retrieval berulang (stride) tidak diimplementasikan.** Untuk jawaban
  pendek, satu retrieval sudah cukup. Retrieval di tengah generasi akan
  membatalkan KV-cache prompt (prefill ulang), dan itu justru menambah
  latency.
- **Model 0,5B lemah di bahasa Indonesia dan dalam mengikuti instruksi.**
  A4 bisa jatuh di ITS dan UniQA karena kemampuan model, bukan karena
  retrieval. Itulah alasan B3 ada: bandingkan A4 dengan B3 (model sama),
  bukan A4 dengan B1.
- **Latency bergantung pada backend.** Kedua teknik memakai HF `generate` yang
  sama, jadi perbandingannya adil. Backend lain (misalnya vLLM dengan prefix
  caching) akan menurunkan angka absolut keduanya.

## 8. Referensi

- Ram dkk. (2023). In-Context Retrieval-Augmented Language Models. arXiv:2302.00083.
- Borgeaud dkk. (2022). Improving language models by retrieving from trillions of tokens (RETRO).
- Jiang dkk. (2025). PipeRAG: Fast Retrieval-Augmented Generation via Adaptive Pipeline Parallelism. KDD '25, doi:10.1145/3690624.3709194 (hanya sebagai pembanding, bukan dasar).
