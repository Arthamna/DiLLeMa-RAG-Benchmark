# Runbook

## Persyaratan RTX 5080 (RETRO/PipeRAG upstream)

RETRO/PipeRAG dijalankan dari kode upstream `amazon-science/piperag@b6eb158`
yang di-copy apa adanya ke `src/rag_benchmark/techniques/piperag/` (`src/`, `qa/`,
`inference/`, `data/model/`). Patch minimal tercatat di
`src/rag_benchmark/techniques/piperag/PATCHES.md`, tanpa komentar tambahan di kode
upstream. Kode itu berjalan di image Docker
`piperag` (`docker/Dockerfile.piperag`) dengan Python 3.11, `torch 2.13.0+cu132`
(`sm_120`), `transformers 4.21.0` seperti upstream, `pytorch-lightning 1.9.5`,
dan `onnxruntime-gpu 1.27`. Host benchmark tidak lagi memerlukan ONNX Runtime
atau FAISS. Driver NVIDIA minimal 580 (R595+ direkomendasikan) dan NVIDIA
Container Toolkit wajib ada.

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
docker compose build piperag
```

Build memeriksa checksum seluruh sumber upstream terhadap `PROVENANCE.json`
dan mengimpor `PerformanceModel` dari direktori QA. `doctor` juga membandingkan
file di image yang benar-benar dijalankan dengan manifest repository. Jika
terjadi `ImportError: cannot import name 'PerformanceModel'`, bangun ulang image
dan jalankan `doctor` sebelum mengulang evaluasi:

```bash
docker compose build piperag
uv run --no-sync python -m rag_benchmark doctor --config configs/experiments/its.yaml
set -a
source .env
set +a
uv run --no-sync python -m rag_benchmark benchmark --config configs/experiments/its.yaml --stage evaluate --output artifacts/benchmarks/its
```

Stage `evaluate` memakai kembali indeks yang sudah dibangun. Hasilnya berada di
`artifacts/benchmarks/its/{dillema,retro,piperag}/metrics.json`, dengan
perbandingan di `leaderboard.csv` dan hasil perplexity/latency di `paper/`.
Jika QA sudah selesai tetapi tahap paper gagal, gunakan `--stage paper` dengan
config dan output yang sama untuk melanjutkan perplexity/latency tanpa mengulang
generasi jawaban. Tahap ini memerlukan `metrics.json` setiap teknik terpilih.

## 1. Menyiapkan checkpoint RETRO di VPS

Sesuai instruksi upstream (`data/model/README.md`), checkpoint RETRO ditaruh di
folder `data/model` milik PipeRAG. Di repository ini folder itu adalah:

```bash
MODEL_DIR=src/rag_benchmark/techniques/piperag/data/model
```

Weights tidak diunduh otomatis. Git dan Docker mengabaikan semua berkas di folder
itu kecuali `README.md` dan `retro.json` upstream. RETRO dan PipeRAG memakai
**file checkpoint yang sama**:

- checkpoint: `$MODEL_DIR/model.ckpt`
- konfigurasi: `$MODEL_DIR/retro.json` (sudah ada dari upstream; isinya sama
  dengan `retro.json` di RETRO commit
  [`6945cdd`](https://github.com/TobiasNorlund/retro/tree/6945cdd53f6472eaad78842c3b9a4a729f677acd))
- Google Drive file ID: `1R53kuW_6uWDCXamQy2AghgeseaIPsAcB`

Arsip upstream berukuran sekitar 6,90 GB. Siapkan sedikitnya 20 GB ruang kosong
untuk menampung arsip dan hasil ekstraksi secara bersamaan:

```bash
df -h .
```

### Mengunduh checkpoint

Google Drive memakai halaman konfirmasi untuk file besar, sehingga `curl -L`
langsung dapat menyimpan HTML alih-alih ZIP. Gunakan `gdown`; `uvx` menjalankannya
tanpa menambah dependency ke project:

```bash
uvx --from gdown gdown --continue   '1R53kuW_6uWDCXamQy2AghgeseaIPsAcB'   --output "$MODEL_DIR/retro-upstream.zip"
```

Opsi `--continue` memungkinkan command yang sama dijalankan lagi setelah koneksi
VPS terputus. Jangan lanjut ke ekstraksi sebelum ZIP lolos pemeriksaan:

```bash
unzip -t "$MODEL_DIR/retro-upstream.zip"
unzip -Z1 "$MODEL_DIR/retro-upstream.zip" | grep -E '(^|/)model\.ckpt$'
```

Ekstrak hanya checkpoint, terlepas dari apakah ZIP menyimpannya di root atau di
subdirektori:

```bash
set -euo pipefail

CHECKPOINT_MEMBER="$(
  unzip -Z1 "$MODEL_DIR/retro-upstream.zip" |
    awk -F/ '$NF == "model.ckpt" && !found { print; found = 1 }'
)"

if [ -z "$CHECKPOINT_MEMBER" ]; then
  echo 'model.ckpt tidak ditemukan di dalam ZIP' >&2
  exit 1
fi

unzip -p "$MODEL_DIR/retro-upstream.zip" "$CHECKPOINT_MEMBER"   > "$MODEL_DIR/model.ckpt.partial"
mv "$MODEL_DIR/model.ckpt.partial" "$MODEL_DIR/model.ckpt"
```

Jika `uvx` tidak tersedia, instal `gdown` ke virtual environment sementara:

```bash
python3 -m venv /tmp/retro-download-venv
/tmp/retro-download-venv/bin/pip install 'gdown>=5,<6'
/tmp/retro-download-venv/bin/gdown --continue   '1R53kuW_6uWDCXamQy2AghgeseaIPsAcB'   --output "$MODEL_DIR/retro-upstream.zip"
```

### Memeriksa konfigurasi

`retro.json` tidak perlu diunduh. Periksa saja bahwa isinya masih sama dengan
RETRO commit `6945cdd`:

```bash
tr -d '
' < "$MODEL_DIR/retro.json" | sha256sum
# hasil yang benar: 09e396f61b2e04d31d278d853504433a73beebac0bdcb5c7ee1626104cba3269
```

Upstream tidak menerbitkan checksum checkpoint di README-nya. Setelah unduhan
pertama yang sukses, simpan hash lokal bersama hasil eksperimen agar file yang
sama dapat diverifikasi pada VPS atau run berikutnya:

```bash
test -s "$MODEL_DIR/model.ckpt"
sha256sum "$MODEL_DIR/model.ckpt" | tee "$MODEL_DIR/SHA256SUMS.local"
sha256sum --check "$MODEL_DIR/SHA256SUMS.local"
```

`SHA256SUMS.local` juga diabaikan Git karena berada di folder model. Salin
hash-nya ke penyimpanan hasil/metadata yang persisten. Manifest benchmark akan
merekam SHA-256 checkpoint yang benar-benar dipakai.

Setelah hash tersimpan, arsip 6,90 GB boleh dihapus untuk menghemat ruang:

```bash
rm -- "$MODEL_DIR/retro-upstream.zip"
```

Verifikasi berkas sebelum menjalankan benchmark:

```bash
ls -lh "$MODEL_DIR/model.ckpt" "$MODEL_DIR/retro.json"
```

`retro.model_dir` di YAML (default folder di atas) di-mount read-only ke
`$WORKSPACE/data/model`, lokasi yang di-hard-code upstream
(`evaluation_perplexity_all.py`).

## 2. Setup dan doctor

1. Salin `.env.example` ke `.env`; isi model/kredensial DiLLeMa.
2. Jalankan `bash scripts/setup_ubuntu.sh` (environment host).
3. Jalankan `docker compose build piperag`.
4. Jalankan `doctor`:

```bash
set -a; source .env; set +a
uv run --no-sync python -m rag_benchmark doctor --config configs/experiments/its.yaml
```

`doctor` menjalankan container `piperag` dan memeriksa CUDA, `sm_120`,
provider ONNX CUDA, versi `transformers 4.21.x`, keberadaan checkpoint,
kecocokan berkas upstream dengan
`src/rag_benchmark/techniques/piperag/PROVENANCE.json`, dan
berkas index pada manifest.

## 3. Alur upstream yang dijalankan

Semua perhitungan dilakukan script upstream; benchmark hanya menyiapkan input
domain dan membaca output. Data, index, dan output upstream berada di
`retro.data_dir` (default `artifacts/piperag/`, di-mount ke
`$WORKSPACE/data/datasets`).

| Stage | Script upstream (cwd) | Catatan domain |
|---|---|---|
| index | `src/data/tokenize_and_chunk.py` → `embed_chunks.py` → `train_faiss_index.py` → `populate_faiss_index.py` | Satu index per koleksi (`its`, `uniqa_en`, `uniqa_it`) untuk QA, plus index `paper_db` (tanpa hold-out 10%) dan chunk `paper_val`. `index_type: auto` = `IVF{nlist},PQ64`, `nlist` = pangkat 2 dengan ≥39 vektor/list. |
| QA | `qa/generate_answer_using_faiss.py` | RETRO `--use-stale 0`, PipeRAG `--use-stale 1`; `--min_len = --max_len = 64 + max_new_tokens`; `no_repeat_ngram_size=3`. Skor tambahan dari `qa/eval_na_quality.py`. |
| perplexity | `src/evaluation_perplexity_all.py --mode original/stale/stale_dynamic_nprobe` | Grid nprobe {1..64} × interval {64,32,16,8} sesuai upstream. |
| profil | `inference/test_sbert_performance.py`, `test_retrieval_performance.py`, `inference_client.py --mode profile_local_generation`, `src/generate_retro_onnx.py` | Pickle performa di `artifacts/piperag/_performance/`. |
| latency | `inference/faiss_server.py` (+`--use_perf_model`) dan `evaluate_rag_performance.py --mode fixed_nprobe/dynamic_nprobe` | Server dan client berjalan dalam satu container. |

Hasil gabungan perplexity×latency ditulis ke `<output>/paper/pareto.{json,csv,png}`;
DataFrame mentah upstream ke `paper/perplexity_upstream.json` dan
`paper/latency_upstream.json`.

```bash
uv run --no-sync python -m rag_benchmark benchmark   --config configs/experiments/its.yaml --techniques retro,piperag   --stage all --output artifacts/benchmarks/its-piperag-upstream
```

### Batas memori GPU 16 GB

Hanya dua penyesuaian runtime yang aktif, keduanya tanpa mengubah hasil:

- `PIPERAG_BOOTSTRAP_DEVICE=cpu` (patch P4): model PyTorch yang hanya membuat
  state awal ONNX dimuat di CPU sehingga VRAM dipakai ONNX Runtime saja.
- `paper_evaluation.max_eval_batch_size` → `PIPERAG_MAX_EVAL_BATCH_SIZE` (patch
  P6): membatasi batch perplexity upstream (64 × 1.024 token). Perplexity
  dihitung sebagai mean per token sehingga ukuran batch tidak mengubah angka.

Patch P3 (bias posisi O(L)) mencegah OOM pada decoding cached sampai 1.024
token; identik secara matematis dengan upstream.

### Menjalankan benchmark secara detach

`benchmark -d/--detach` tetap tersedia dan menulis `benchmark.log` serta
`benchmark.pid` di direktori output. Log setiap perintah upstream juga ditulis ke
`artifacts/piperag/<dataset>/logs/`.

## 4. Acceptance full-run

- `doctor` berstatus `ok` dan `vendor.mismatched` kosong.
- `index-manifest.json` berisi semua koleksi; peringatan `index_warnings`
  (korpus kecil untuk IVF/PQ) dicatat di manifest.
- `retro/metrics.json` dan `piperag/metrics.json` berisi
  `upstream_na_quality` (F1/recall/precision upstream) selain metrik benchmark.
- `paper/pareto.csv` berisi baris `retro` dan `piperag`.

Checkpoint upstream dominan Inggris dan tidak di-fine-tune pada ITS/UniQA;
kualitas Indonesia/Italia yang rendah harus dicatat sebagai keterbatasan model.

## Dataset tambahan

Tiga dataset tambahan memakai alur benchmark yang sama:

| Dataset | Folder | Task | Isi |
|---|---|---|---|
| `nq_open` | `dataset/nq-open/` | `qa` | `questions.jsonl` (3.610 pertanyaan NQ-open dev) dan `corpus.jsonl` (Wikipedia yang sudah difilter) |
| `c4_realnewslike` | `dataset/c4-realnewslike/` | `lm` | `db.jsonl` (database retrieval) dan `eval.jsonl` (teks evaluasi perplexity) |
| `wikipedia_en` | `dataset/wikipedia-20231101-en/` | `lm` | `db.jsonl` dan `eval.jsonl` |

### Mengunduh

Semua pengaturan ada di `configs/datasets.yaml`. Jalankan dari root repository:

```bash
uv run --no-sync --with "pyarrow>=17,<22" --with hf_xet python scripts/download_datasets.py --dataset all
```

Opsi `--dataset` menerima `c4-realnewslike`, `wikipedia-en`, `nq-open`, atau `all`.
Pakai `pyarrow` di bawah versi 22, karena versi 22 ke atas memerlukan NumPy 2 dan
benchmark memakai NumPy 1.x. Setiap folder berisi `manifest.json` dengan commit
Hugging Face, daftar shard, SHA-256 file, dan jumlah dokumen.

Untuk NQ-open, script memindai shard Wikipedia di `nq_open.wiki_shards`. Nilai
bawaannya `all`, yaitu 41 shard dengan total sekitar 11,6 GB. Pastikan ada ruang
disk sedikitnya 30 GB untuk semua dataset.

### Korpus NQ-open: `answer-filtered`

NQ-open tidak berisi dokumen. Script membuat korpus dari Wikipedia 20231101.en
dengan aturan berikut:

1. Sebuah artikel menjadi kandidat untuk sebuah pertanyaan jika judulnya memuat
   kata kunci dari pertanyaan itu.
2. Kandidat disimpan jika `answer_search_chars` karakter pertamanya memuat salah
   satu jawaban sebagai kata utuh.
3. Setiap pertanyaan menyimpan `docs_per_question` kandidat dengan kata kunci
   judul terbanyak. Artikel ini menjadi `gold_doc_ids` untuk metrik retrieval.
4. Script menambahkan `distractor_docs` artikel acak dengan seed tetap.

`configs/experiments/nq_open.yaml` berisi `dataset_options.corpus: answer-filtered`.
Benchmark membandingkan nilai ini dengan `dataset/nq-open/manifest.json` dan
berhenti jika keduanya berbeda.

`manifest.json` mencatat `answer_coverage`, yaitu persentase pertanyaan yang
punya minimal satu artikel berisi jawaban. `answer_coverage_title_overlap_2`
hanya menghitung artikel yang judulnya berbagi minimal dua kata kunci dengan
pertanyaan. Kedua angka ini adalah batas atas skor QA.

Keterbatasan yang harus dicatat di laporan:

- Jawaban NQ-open dibuat dari Wikipedia 2018, sedangkan korpus berasal dari
  Wikipedia 2023. Sebagian jawaban bisa sudah berubah.
- Korpus yang difilter dengan jawaban membuat retrieval lebih mudah daripada
  retrieval di seluruh Wikipedia.
- Artikel yang judulnya hanya berbagi satu kata kunci sering tidak relevan.

### Metrik QA

Semua 3.610 pertanyaan masuk split `test`, dan semuanya dievaluasi. Selain EM dan
F1, `metrics.json` berisi:

- `answer_contains`: 1 jika salah satu jawaban muncul sebagai kata utuh di prediksi.
- `short_answer_em` dan `short_answer_f1`: EM dan F1 pada kalimat pertama prediksi.
  RETRO selalu menghasilkan 64 token, sehingga EM penuh hampir selalu 0.
- Grup `answer_in_corpus`: skor yang sama untuk pertanyaan yang jawabannya ada di korpus.

### Perplexity (task `lm`)

RETRO dan PipeRAG memakai stage paper upstream (`evaluation_perplexity_all.py`).
Untuk task `lm`, `db.jsonl` menjadi index `paper_db` dan `eval.jsonl` menjadi
`paper_val`, tanpa holdout 10%. Stage QA dilewati. `retro/metrics.json` dan
`piperag/metrics.json` berisi grid perplexity, baris `headline` (nprobe dari
config, interval 64), dan baris `best`.

DiLLeMa memakai `techniques/dillema/perplexity.py` dengan generator Hugging Face
lokal (`generator.active: qwen`). Setiap dokumen evaluasi dipotong menjadi chunk
64 token. Chunk sebelumnya menjadi query retrieval untuk chunk berikutnya, lalu
model menghitung negative log-likelihood chunk itu dengan konteks hasil retrieval.
Pengaturannya ada di blok `lm_evaluation`. Mode `no_retrieval` memberi baseline
tanpa konteks.

Perplexity bergantung pada tokenizer, jadi angka Qwen dan RETRO (T5) tidak bisa
dibandingkan langsung. Gunakan `bits_per_byte` untuk perbandingan lintas model.
Nilai RETRO/PipeRAG adalah `bits_per_byte_estimate`, karena jumlah token dihitung
dari chunk 64 token yang sudah di-padding. Angka itu adalah batas atas.

### Menjalankan evaluasi

`scripts/run_eval.sh <dataset> <technique>` memuat `.env`, menjalankan `doctor`
untuk RETRO/PipeRAG, lalu menjalankan benchmark untuk satu teknik:

```bash
bash scripts/run_eval.sh nq_open dillema
bash scripts/run_eval.sh nq_open retro
bash scripts/run_eval.sh nq_open piperag
bash scripts/run_eval.sh c4_realnewslike dillema
bash scripts/run_eval.sh c4_realnewslike retro
bash scripts/run_eval.sh c4_realnewslike piperag
bash scripts/run_eval.sh wikipedia_en dillema
bash scripts/run_eval.sh wikipedia_en retro
bash scripts/run_eval.sh wikipedia_en piperag
```

Hasil ada di `artifacts/benchmarks/<dataset>/<technique>/metrics.json`, dan
`leaderboard.csv` merangkum semua teknik yang sudah selesai. RETRO dan PipeRAG
memakai index yang sama. Jika `artifacts/piperag/<dataset>/index-manifest.json`
sudah ada, script memakai `STAGE=evaluate` sehingga teknik kedua tidak membangun
ulang index. Jika config index berubah, jalankan dengan `STAGE=all`. Variabel
`OUTPUT` mengganti folder hasil, dan `DETACH=1` menjalankan benchmark di latar
belakang.

### DiLLeMa pada C4 dan Wikipedia: Qdrant server dan resume

Untuk C4 dan Wikipedia, jalankan DiLLeMa dengan Qdrant server, bukan Qdrant mode
lokal. Mode lokal (tanpa `QDRANT_URL`) menyimpan semua titik di memori Python dan
memindai semua titik untuk setiap query. Pada laptop, satu query memerlukan sekitar
0,35 detik untuk 10.000 titik dan 1 detik untuk 30.000 titik. RAM proses sekitar
1,7 GB untuk 30.000 titik setelah koleksi dibuka ulang. Database 50.000 dokumen
menjadi ratusan ribu chunk. Evaluasi perplexity menjalankan satu query untuk
setiap chunk 64 token, yaitu sampai 15 query per dokumen. Dengan 1.000 dokumen
evaluasi, jumlahnya sekitar 15.000 query, empat kali lebih banyak dari 3.610
query NQ-open. Kombinasi ini menghabiskan RAM WSL dan memerlukan puluhan jam.

1. Set Qdrant server di `.env`:

   ```bash
   QDRANT_URL=http://localhost:6333
   ```

2. Jalankan evaluasi. Jika `QDRANT_URL` menunjuk ke `localhost:6333`,
   `run_eval.sh` menjalankan `docker compose --profile qdrant up -d qdrant`
   dan menunggu server siap. Data server ada di `artifacts/qdrant-server/`.

   ```bash
   bash scripts/run_eval.sh wikipedia_en dillema
   ```

Index lokal tidak dipindahkan ke server. Run pertama dengan `QDRANT_URL` membangun
index lagi di server.

Pada server, indexing memakai mode bulk upload. Koleksi dibuat tanpa index HNSW
dan payload disimpan di disk. Chunk di-embed dan diunggah per blok 50.000 chunk.
Setelah blok terakhir, index HNSW dinyalakan lagi dan log menunggu sampai status
koleksi `green`. Satu request boleh berjalan selama `QDRANT_TIMEOUT` detik (bawaan
300). Request yang gagal diulang sampai 6 kali dengan jeda yang makin panjang.

Evaluasi perplexity DiLLeMa menyimpan hasil secara bertahap di
`artifacts/benchmarks/<dataset>/dillema/_resume/`:

- `contexts.jsonl`: satu baris untuk setiap query retrieval yang selesai.
- `scores.jsonl`: satu baris untuk setiap dokumen dan mode yang selesai dihitung.

Jika proses berhenti, jalankan perintah yang sama lagi. `run_eval.sh` memakai
`STAGE=evaluate` jika file resume cocok dengan `QDRANT_URL` sekarang, sehingga
index tidak dibangun ulang dan pekerjaan yang sudah selesai dilewati. File `.meta.json`
mencatat dataset, index, tokenizer, dan konfigurasi `lm_evaluation`. Jika salah
satunya berubah, file resume dimulai dari awal. Hapus folder `_resume` untuk
memaksa evaluasi ulang.

Log mencetak progres sedikitnya sekali per menit, dengan ETA, RSS proses, dan
RAM sistem yang tersisa. Jika RAM yang tersisa terus turun, hentikan run sebelum
WSL kehabisan memori.

Di WSL, batas memori bawaan adalah 50% RAM Windows. Untuk mengubahnya, buat
`%UserProfile%\.wslconfig` di Windows, lalu jalankan `wsl --shutdown`:

```ini
[wsl2]
memory=24GB
swap=16GB
```

Untuk memeriksa apakah proses dihentikan oleh OOM killer (proses yang dihentikan
kernel karena RAM habis), jalankan `sudo dmesg -T | grep -i -E "killed process|out of memory"`
sebelum WSL di-restart.



# NEWEST


```
sudo apt-get update
sudo apt-get install -y build-essential python3-dev curl ca-certificates

bash scripts/setup_ubuntu.sh
```

```
mkdir -p artifacts/benchmarks

nohup bash -lc '
set -euo pipefail

set -a
source .env
set +a

export CC="$(command -v gcc)"
export PYTHONUNBUFFERED=1

test -f "${HF_MODEL_NAME:?Isi HF_MODEL_NAME di .env}/config.json"

MODEL_DIR=src/rag_benchmark/techniques/piperag/data/model
mkdir -p "$MODEL_DIR"

if [ ! -s "$MODEL_DIR/model.ckpt" ]; then
  cp --reflink=auto models/model.ckpt "$MODEL_DIR/model.ckpt"
fi

test -s "$MODEL_DIR/model.ckpt"
test -f "$MODEL_DIR/retro.json"

docker compose build piperag

for dataset in its; do
  echo "=== Mulai ${dataset}: $(date -Is) ==="

  .venv/bin/python -m rag_benchmark doctor \
    --config "configs/experiments/${dataset}.yaml"

  .venv/bin/python -u -m rag_benchmark benchmark \
    --config "configs/experiments/${dataset}.yaml" \
    --techniques dillema,retro,piperag \
    --stage all \
    --output "artifacts/benchmarks/${dataset}"

  echo "=== Selesai ${dataset}: $(date -Is) ==="
done

echo "=== Seluruh benchmark selesai ==="
' > artifacts/benchmarks/its.log 2>&1 < /dev/null &

echo "$!" > artifacts/benchmarks/its.pid
echo "PID: $(cat artifacts/benchmarks/its.pid)"
```



```
tail -n 100 -f artifacts/benchmarks/its.log
```
