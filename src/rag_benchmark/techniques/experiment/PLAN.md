# Rencana: PipeRAG/RETRO + Late Chunking di stack `transformers` modern

Makalah: Günther dkk., *Late Chunking: Contextual Chunk Embeddings Using
Long-Context Embedding Models* (arXiv:2409.04701v3).
Kode referensi: `github.com/jina-ai/late-chunking` @ `1d3bb02` (23 Des 2024).

Target folder ini: **satu environment baru** (transformers versi baru) tempat
PipeRAG/RETRO **dan** late chunking berjalan bersama di proses yang sama.
Folder vendor `techniques/piperag/` tetap tidak disentuh (tetap byte-identik
dengan upstream, `doctor` tetap hijau) dan menjadi **acuan kebenaran** untuk
uji ekuivalensi.

## 0. Status implementasi (2026-12-07)

Penyimpangan dari rencana awal, beserta alasannya:

- **Environment:** venv host (`.venv`, Python 3.12, `transformers 4.57.6`,
  `torch 2.13`, `sentence-transformers 3.4.1`) ternyata sudah lebih baru dari
  4.43.4 dan jina-v2 jalan di sana (spike Fase 0). Karena itu image/compose
  terpisah **tidak dibuat**; cukup extra `experiment` di `pyproject.toml`
  (`faiss-cpu`, `einops`). Bagian 3 di bawah tetap dipertahankan sebagai
  catatan rencana.
- **Golden set:** dibuat dari venv legacy (Python 3.10, `transformers 4.21.0`,
  CPU) dengan checkpoint RETRO kecil berbobot acak, karena `model.ckpt` asli
  dan GPU tidak tersedia di mesin ini (`tools/make_golden.sh`).
- **Struktur folder:** `piperag_modern/` sesuai rencana; `late_chunking/`
  berisi `pooling.py`, `alignment.py`, `embedder.py`, `beir.py`; `encoders/`
  menjadi satu modul; tes ada di `tests/`. Folder `tests/` di root repo
  di-gitignore, jadi tes ditaruh di dalam paket.

| Fase | Status |
|---|---|
| 0 spike env | selesai: jina-v2 jalan di transformers 4.57.6 (`code_revision` di-pin) |
| 1 golden set | selesai: `tools/golden_legacy.py` |
| 2 port + G1–G5 | selesai: semua gerbang lulus (lihat PORT.md) |
| 3 late chunking | selesai: 14 tes, termasuk kesamaan dengan kode repo dan contoh Berlin README |
| 4 BEIR + matriks | BEIR tereplikasi (SciFact 64.20/66.10 = referensi persis; NFCorpus 23.66/30.04 vs 23.46/29.98). Smoke end-to-end (QA retro+piperag, perplexity 4 mode) lulus di checkpoint kecil. Hasil retrieval ITS di README |
| 5 perplexity | mode `original`, `stale`, `no_retrieval`, `one_retrieval` di-port; `stale_dynamic_nprobe` + latency ONNX tidak di-port (butuh profil GPU) |
| 6 span pooling | tidak dikerjakan (opsional; tidak ada τ resmi) |
| 7 integrasi | CLI sendiri (`python -m rag_benchmark.techniques.experiment`); `benchmark.py`/`registry.py` tidak diubah |

---

## 1. Konfigurasi dari repo referensi (terverifikasi dari kode)

| Parameter | Nilai di repo | Lokasi |
|---|---|---|
| Strategi chunk default | `fixed` | `run_chunked_eval.py` `DEFAULT_CHUNKING_STRATEGY` |
| Ukuran chunk fixed | **256 token** (tokenizer model embedding, tanpa special token) | `DEFAULT_CHUNK_SIZE`, `Chunker.chunk_by_tokens` |
| Chunk kalimat | **5 kalimat** (`.`, `!`, `?` diikuti spasi) | `DEFAULT_N_SENTENCES`, `chunk_by_sentences` |
| Chunk semantik | LlamaIndex `SemanticSplitterNodeParser` default, `embed_batch_size=1` | `chunking.py` |
| Model default | `jinaai/jina-embeddings-v2-small-en` | `--model-name` |
| Batch size | **1** dokumen | `BATCH_SIZE` |
| Truncation | CLI default `None` (tanpa truncation); default kelas task `8192` | `DEFAULT_TRUNCATE_MAX_LENGTH`, `AbsTaskChunkedRetrieval.__init__` |
| **Makro-chunk** (`long_late_chunking_embed_size`) | **`0` = long late chunking mati**. Tidak ada nilai default aktif; harus diberi lewat CLI | `DEFAULT_LONG_LATE_CHUNKING_EMBED_SIZE` |
| **Overlap** (`long_late_chunking_overlap_size`) | **256** (CLI default); 512 di default kelas, tapi selalu ditimpa CLI | `DEFAULT_LONG_LATE_CHUNKING_OVERLAP_SIZE` |
| Bila makro > 0 | truncation otomatis dimatikan | `run_chunked_eval.main` |
| **Temperatur τ** | **Tidak ada.** Repo hanya evaluasi; tidak ada kode training/span pooling | (dicari: `temperature`, `InfoNCE`) |
| Dependensi | `transformers==4.43.4`, `torch==2.4.0`, `mteb==1.14.20`, `datasets==2.19.1`, `llama-index==0.11.10`, `einops==0.6.1` | `pyproject.toml` |

### Detail algoritma yang harus ditiru persis

**Long late chunking** (`_embed_with_overlap`), E = makro, O = overlap, langkah `s = E − O`:

```text
if n_tokens > E: windows = [(i, min(i+E, n)) for i in range(0, n, s)]
else:            windows = [(0, n)]
untuk tiap window: forward pass pada SLICE MENTAH input_ids/attention_mask
  window pertama  -> simpan semua token embedding
  window berikutnya -> buang O embedding pertama  ([:, O:])
concat -> token embedding sepanjang n
```

- Window adalah potongan mentah dari tokenisasi penuh: `[CLS]` hanya ada di
  window pertama, `[SEP]` hanya di window terakhir. Tidak ada special token
  yang disisipkan per window.
- Window k setelah dibuang O token menutup `[ks+O, ks+E)`, persis menyambung
  window sebelumnya. Window terakhir yang lebih pendek dari O menjadi kosong
  (tokennya sudah tertutup) — benar, tapi forward pass-nya mubazir.
- Syarat: `E > O`.

**Special token** (`_extend_special_tokens`): rentang chunk dihitung tanpa
special token, lalu digeser +1 (`[CLS]`) + jumlah token instruksi. Chunk
pertama **ikut menyerap** `[CLS]` + instruksi; chunk terakhir **ikut menyerap**
`[SEP]`.

**Pooling** (`chunked_pooling`): mean `embeddings[start:end]`. Chunk dengan
panjang 0 **dibuang**, dan hasil **tidak dinormalisasi** (similarity pakai dot
product dengan embedding kueri dari `model.encode`).

Konsekuensi untuk PipeRAG:
- Kita **tidak boleh** membuang chunk: `embeddings.npy` harus punya baris yang
  sama persis dengan `chunks.npy` → chunk kosong diberi fallback naive.
- FAISS upstream memakai `METRIC_L2` atas vektor ter-normalisasi
  (`normalize_embeddings=True`) → hasil pooling **di-L2-normalize** sebelum
  disimpan sebagai `float16`.

### Yang tetap tidak tersedia

- Nilai makro/overlap yang dipakai untuk Gambar 4 makalah (Sec 4.3) tidak
  tercatat di repo maupun teks makalah.
- τ dan learning rate span pooling tidak ada di repo atau teks makalah. Makalah
  merujuk setelan Günther dkk. 2023 (jina-v2) dan Sturua dkk. 2024 (jina-v3).
  Untuk Fase 6 τ diperlakukan sebagai hiperparameter yang disapu, bukan nilai
  makalah.

### Default yang dipakai di sini

| Varian | E (makro) | O (overlap) | Alasan |
|---|---|---|---|
| `late_jina` | 8192 | 256 | E = konteks model; O = default CLI repo |
| `late_minilm` | 512 | 128 | MiniLM punya 512 posisi; O=256 tidak memberi cukup token baru per window. Disapu |

Sapuan: O ∈ {0, 64, 128, 256}; untuk Jina juga E ∈ {512, 2048, 8192} agar efek
konteks terlihat walau dokumen ITS/UniQA pendek.

---

## 2. Masalah kompatibilitas PipeRAG dengan transformers baru

Hasil survei kode vendor (`techniques/piperag/`):

| # | Titik patah | Lokasi | Dampak di transformers ≥4.4x |
|---|---|---|---|
| K1 | `from transformers.generation_utils import GenerationMixin` | `src/modeling_retro.py`, `modeling_retro_original.py`, `modeling_retro_inference.py` | Modul dipindah ke `transformers.generation.utils`. `generate()` modern juga menuntut `generation_config`, `can_generate()`, `main_input_name`, validasi `model_kwargs`, dan Cache API — rapuh untuk `nn.Module` biasa |
| K2 | `model.generate(do_sample=False, num_beams=1, min_length, max_length, stale=...)` | `qa/generate_answer_using_faiss.py:134` | Kwarg kustom (`stale`) ditolak validasi kwargs modern |
| K3 | `RetroModelLMHeadLightning.load_from_checkpoint(...)` (PL 1.9.5) | `qa/*`, `inference/inference_client.py`, `src/generate_retro_onnx.py` | PL 2.x + `torch.load(weights_only=True)` default di torch ≥2.6 |
| K4 | `SentenceTransformer("all-MiniLM-L6-v2")` hard-coded | `qa/faiss_retrieval.py`, `inference/faiss_server.py`, `src/data/embed_chunks.py`, `src/retrieval.py` | Bukan error, tapi encoder kueri tidak bisa diganti ke Jina |
| K5 | Tokenizer `t5-base` fast di `tokenizers 0.12.1` | `src/data/tokenize_and_chunk.py` | Hasil tokenisasi di `tokenizers` baru harus dibuktikan identik |
| K6 | `sentence-transformers==2.2.2` + `huggingface_hub<0.26` | Dockerfile | Diganti `sentence-transformers` 3.x; `encode(output_value=..., normalize_embeddings=True)` tetap ada |
| K7 | `sys.path.append('../src')`, `$WORKSPACE`, `.replace('-','_')` | hampir semua skrip | Hilang setelah diport menjadi paket Python biasa |

Hanya `LogitsProcessorList`, `AutoTokenizer`, `NewGELUActivation` yang dipakai
dari transformers selain K1 — ketiganya stabil di versi baru.

---

## 3. Target environment

| Paket | Vendor (lama) | Experiment (baru) | Catatan |
|---|---|---|---|
| Python | 3.11 | 3.11 | |
| torch | 2.13+cu132 | 2.13+cu132 | Sama (dibutuhkan sm_120 RTX 50) |
| transformers | 4.21.0 | **4.43.4** | = versi teruji repo late-chunking; jina-v2/v3 `trust_remote_code` jalan. Spike: coba versi 4.x terbaru, naikkan bila jina-v2 dan uji ekuivalensi lolos |
| tokenizers | 0.12.1 (build dari source) | wheel bawaan transformers | Lolos uji K5 dulu |
| sentence-transformers | 2.2.2 | 3.0.x | |
| pytorch-lightning | 1.9.5 | **tidak dipakai** di jalur inferensi (opsional `lightning` 2.x untuk training) | lihat C2 |
| faiss | faiss-cpu 1.7.4 | faiss-cpu 1.7.4 → 1.8 bila lolos | Format index kompatibel; baca index lama diuji |
| onnxruntime-gpu | 1.27 | 1.27 | Hanya Fase 5 |
| einops | 0.6.0 | 0.6.1 | |
| mteb / datasets / llama-index | — | extra `[beir]` terpisah: `mteb==1.14.20`, `datasets==2.19.1`, `llama-index==0.11.10` | Hanya untuk replikasi BEIR; dipisah agar tidak mengunci dependensi utama |

Lingkungan disediakan sebagai image sendiri:
`experiment/docker/Dockerfile` + `experiment/compose.yaml` (service
`piperag-modern`). Tidak ada perubahan pada `docker/Dockerfile.piperag`.

---

## 4. Struktur folder

```text
techniques/experiment/
├── PLAN.md
├── PORT.md                    # tabel perubahan C1..Cn vs vendor (seperti PATCHES.md)
├── PORT_PROVENANCE.json       # SHA-256 file vendor sumber tiap modul port
├── __init__.py
├── docker/Dockerfile
├── compose.yaml
├── requirements.txt           # pin stack modern
├── requirements-beir.txt
├── piperag_modern/            # port PipeRAG yang jalan di stack baru (paket biasa, tanpa sys.path hack)
│   ├── __init__.py
│   ├── modeling/              # modeling_retro*.py hasil port (tanpa GenerationMixin)
│   ├── generation.py          # C1: greedy decoder eksplisit (semantik HF 4.21 greedy_search)
│   ├── checkpoint.py          # C2: load model.ckpt tanpa Lightning
│   ├── data/                  # tokenize_and_chunk, train/populate faiss index, dataset_retro
│   ├── retrieval.py           # FaissRetriever + cache (dari P2) dengan encoder injectable (C3)
│   ├── qa.py                  # setara qa/generate_answer_using_faiss.py (+P1, P8)
│   └── perplexity.py          # Fase 5: setara evaluation_suite/perplexity
├── encoders/
│   ├── base.py                # protokol QueryEncoder / ChunkEncoder
│   ├── naive.py               # embed chunk ter-decode (perilaku upstream), MiniLM / Jina
│   └── late.py                # late chunking + long late chunking
├── late_chunking/
│   ├── alignment.py           # chunk T5 64-token → rentang karakter → rentang token encoder
│   ├── pooling.py             # embed_with_overlap(), chunked_pooling() (tiruan persis repo)
│   └── beir_check.py          # replikasi BEIR (extra [beir])
├── runner.py                  # run_index / run_evaluate, output format = piperag.runner
├── pipeline.py                # RetroModernPipeline, PipeRagModernPipeline (replay)
├── cli.py                     # python -m rag_benchmark.techniques.experiment ...
└── tests/
    ├── test_alignment.py
    ├── test_pooling.py            # cocok dengan chunked_pooling/_embed_with_overlap referensi
    ├── test_generation_equiv.py   # vs golden output image vendor
    └── test_tokenize_equiv.py
```

Port bersifat **salinan + perubahan tercatat**, bukan import dari vendor, karena
vendor bergantung pada `sys.path` dan transformers 4.21 saat import.

---

## 5. Perubahan port (isi `PORT.md`)

| ID | Perubahan | Bukti tidak mengubah hasil |
|---|---|---|
| C1 | Ganti `GenerationMixin` dengan `generation.greedy_generate(model, input_ids, min_length, max_length, **model_kwargs)`: loop `prepare_inputs_for_generation` → `forward` → argmax, `MinLengthLogitsProcessor` (EOS = −inf sampai `min_length`), update `past_key_values`/state stale seperti `_update_model_kwargs_for_generation` 4.21 | Token output identik dengan golden (G2) |
| C2 | `checkpoint.load_retro(ckpt, config, retriever)`: `torch.load(weights_only=False)`, ambil `state_dict`, buang prefiks Lightning, `load_state_dict(strict=True)` | `state_dict` identik + logits identik (G3) |
| C3 | Encoder kueri & chunk jadi parameter (`QueryEncoder`), bukan hard-coded MiniLM | Dengan MiniLM: embedding kueri identik (G4) |
| C4 | `embed_chunks` → `encoders.naive` / `encoders.late` | Naive MiniLM: `embeddings.npy` cos ≥ 0.9999 vs vendor (G4) |
| C5 | Bawa P1 (input file, truncation pertanyaan), P2 (`FaissRetriever`), P3 (bias posisi 1×L), P6 (batch cap), P7, P8 (`export_neighbours`) dari vendor | Diuji lewat G2 |
| C6 | Hapus `sys.path` hack, `$WORKSPACE`, `.replace('-','_')`; path eksplisit | Tidak menyentuh komputasi |

---

## 6. Late chunking di atas chunk RETRO

Chunk RETRO = 64 token **T5** (terkunci checkpoint). Encoder memakai tokenizer
lain. Langkah per dokumen:

1. Encode ulang `text` dengan tokenizer T5 (sama dengan `tokenize_and_chunk`,
   `add_special_tokens=True`) + `offset_mapping`. Assert: id token == baris
   `chunks.npy` (tanpa pad) untuk dokumen itu.
2. Rentang karakter chunk j = `[min start, max end)` token non-special di blok
   64 token ke-j.
3. Tokenisasi dokumen (+ instruksi bila model butuh) dengan tokenizer encoder
   + offset. Token masuk chunk j bila titik tengah offset-nya di rentang j.
   Lalu terapkan aturan `_extend_special_tokens` (CLS+instruksi → chunk
   pertama, SEP → chunk terakhir).
4. Token embedding: forward penuh bila `n ≤ E`, selain itu `embed_with_overlap(E, O)`.
5. Mean-pool per rentang, L2-normalize, simpan `float16`.
6. Chunk kosong (mis. blok berisi hanya `</s>` + pad) atau gagal dipetakan →
   embed naive string hasil decode (= perilaku upstream). Jumlahnya dicatat di
   manifest indeks.

Encoder kueri selalu **naive** (sama dengan makalah dan repo: `encode_queries`).
Untuk jina-v3/nomic, instruksi kueri `retrieval.query` / `search_query: `.

---

## 7. Fase pengerjaan

### Fase 0 — Spike environment (½–1 hari)
- Bangun image `piperag-modern`. Cek: jina-v2-small `trust_remote_code` di
  transformers 4.43.4 dan versi 4.x terbaru; `return_offsets_mapping` T5 dan
  Jina; baca index FAISS buatan vendor.
- Keluaran: pin final di `requirements.txt`.

### Fase 1 — Golden set dari image vendor
Jalankan image vendor lama pada irisan kecil tetap (mis. ITS 50 pertanyaan,
holdout perplexity 20 dokumen) dan simpan ke `artifacts/experiment/golden/`:
`chunks.npy`, `embeddings.npy`, index, `retrieved_chunk_ids`, token jawaban,
logits langkah pertama, perplexity.

### Fase 2 — Port PipeRAG + gerbang ekuivalensi
Port modul (C1–C6). Gerbang wajib sebelum lanjut:

| Gerbang | Kriteria |
|---|---|
| G1 tokenisasi | `chunks.npy`, `seq2chunk`, `chunk2seq` **byte-identik** |
| G2 generasi | token jawaban **identik** untuk `retro` dan `piperag` (`--use-stale 0/1`) |
| G3 model | logits langkah pertama `max abs diff < 1e-4` (fp32) |
| G4 embedding/retrieval | embedding MiniLM cos ≥ 0.9999; top-10 neighbour id identik pada index yang sama |
| G5 perplexity (Fase 5) | selisih relatif < 1e-3 |

Bila G2 gagal karena non-determinisme GPU: bandingkan di CPU fp32 dulu, lalu
catat toleransi GPU secara eksplisit.

### Fase 3 — Inti late chunking
`alignment.py`, `pooling.py`, `encoders/late.py`. Tes:
- `pooling.embed_with_overlap` dan `chunked_pooling` menghasilkan nilai yang
  sama dengan fungsi repo referensi (disalin ke fixture tes, lisensi Apache-2.0).
- `E ≥ n` ⇒ long late chunking == late chunking biasa.
- Satu chunk per dokumen ⇒ late == naive (modulo CLS/SEP).
- Baris `embeddings.npy` == baris `chunks.npy`, norma 1.
- Contoh Berlin (README repo): late 0.8249/0.8498 vs naive 0.7084/0.7535 (toleransi ±0.005).

### Fase 4 — Validasi & matriks eksperimen
1. **Replikasi BEIR** (`beir_check.py`, extra `[beir]`, setelan repo: fixed 256,
   jina-v2-small, batch 1). Target nDCG@10 dari README repo:
   SciFact 64.20 → 66.10, NFCorpus 23.46 → 29.98, FiQA 33.25 → 33.84,
   TREC-COVID 63.36 → 64.70. Toleransi ±0.5 poin.
2. **Matriks** ITS, UniQA, NQ-open:
   `{retro, piperag} × {naive_minilm (=baseline port), late_minilm, naive_jina, late_jina}`.
   `naive_minilm` di stack baru harus sama dengan vendor (G2/G4), jadi semua
   varian dibandingkan di environment yang sama.
3. Metrik: recall@k/MRR/nDCG (dari `export_neighbours`), EM/F1/`answer_contains`,
   waktu indeks, waktu encode kueri.
4. Sapuan E/O (Bagian 1).

### Fase 5 — Paper track (perplexity/latency)
Port `evaluation_suite` + `evaluation_perplexity_all` untuk mode `original`,
`stale`, `stale_dynamic_nprobe`. Latency ONNX/`faiss_server` paling akhir; encoder
Jina menambah biaya encode kueri pada jalur stale, jadi performance model
PipeRAG perlu diprofilkan ulang per encoder.

### Fase 6 (opsional) — Span pooling fine-tuning
Hanya untuk `late_jina` bila Fase 4 positif. InfoNCE dua arah (Eq. 1–2),
`jinaai/fever-span-annotated` + `jinaai/triviaqa-span-annotated`, chunk 64
token saat inferensi. τ ∈ {0.02, 0.05, 0.1} disapu (tidak ada nilai resmi).

### Fase 7 — Integrasi benchmark
Mulai dengan `cli.py` sendiri yang membaca YAML yang sama
(`configs/experiments/its_late_chunking.yaml`, blok `experiment:`). Setelah
stabil: hook minimal di `techniques/registry.py` dan `benchmark.py`
(`retro_modern`, `piperag_modern`, `*_late`). Tambah bagian di `RUN.md`.

---

## 8. Risiko

| Risiko | Mitigasi |
|---|---|
| Greedy decoder port tidak identik dengan `generate()` 4.21 (state stale, cache) | Golden set + G2; port mengikuti urutan panggilan 4.21 baris demi baris |
| Tokenizer T5 di `tokenizers` baru berbeda | G1; bila gagal, pin `tokenizers` yang identik atau simpan `chunks.npy` dari vendor |
| jina-v2 remote code rusak di transformers terbaru | Pin 4.43.4 (teruji repo referensi) |
| Checkpoint PL 1.x gagal di-load | C2 tidak memakai Lightning sama sekali |
| `mteb`/`llama-index` lama mengunci dependensi | Requirements `[beir]` terpisah, env sendiri bila perlu |
| Efek encoder tercampur dengan efek late chunking | Varian `naive_jina` |

## 9. Definition of done

- `doctor` vendor tetap hijau; tidak ada file di `techniques/piperag/` yang berubah.
- G1–G4 lulus dan tercatat di `PORT.md`.
- Tes Fase 3 lulus; replikasi BEIR dalam ±0.5 nDCG@10.
- Satu perintah menjalankan seluruh matriks Fase 4 dan menulis `metrics.json`
  berformat sama dengan `retro`/`piperag`.
