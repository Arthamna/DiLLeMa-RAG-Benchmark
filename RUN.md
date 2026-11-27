# Runbook

## DiLLeMa, BGE-M3, Self-RAG, dan RankZephyr pada `feat/old-90`

Jalankan dari root repository pada branch `feat/old-90`; tidak perlu membuat
branch baru. Preset `rankify-pipe-retro-90-its.yaml` dan
`rankify-pipe-retro-90-uniqa.yaml` memakai konfigurasi `feat/pipe-retro-90`
dan teknik dari commit `74a43a5` di `feat/rankify`.

Empat keluarga menghasilkan 10 varian: DiLLeMa, lima BGE-M3, dua Self-RAG,
dan dua RankZephyr. Tidak memerlukan Java, worker Rankify, atau layanan Docker
RETRO/PipeRAG. Command dan preset RETRO/PipeRAG di bagian selanjutnya tetap
tersedia secara terpisah.

### Setup

```bash
bash scripts/setup_ubuntu.sh
bash scripts/setup_rank_zephyr_ubuntu.sh
uv run --no-sync pytest
```

Setup utama mempertahankan Torch `2.13.0` CUDA `13.2` dan bitsandbytes
`0.50.2`, serta memasang extras BGE-M3/Self-RAG. Worker RankZephyr memakai
environment `.venv-rank-llm` sendiri dengan lockfile dari branch sumber:
Torch `2.10.0` CUDA `12.9`, vLLM `0.19.1`, bitsandbytes `0.49.2`, dan revision
RankLLM yang dipin. Jangan menggabungkan dependency worker ke `.venv` utama.
Script worker memeriksa CUDA sebelum benchmark dijalankan.

Runtime utama juga mengunci `datasets==3.6.0` dan `pyarrow==17.0.0`. Pin ini
diperlukan karena NumPy tetap `1.26.x` untuk kompatibilitas RETRO/ONNX, sedangkan
PyArrow 26 membutuhkan NumPy 2. Jika environment pernah tersinkron dengan
PyArrow 26, perbaiki dari root repository setelah menarik lockfile terbaru:

```bash
rtk proxy bash scripts/setup_ubuntu.sh
rtk proxy .venv/bin/python -c 'import numpy, datasets, pyarrow; print(numpy.__version__, datasets.__version__, pyarrow.__version__)'
```

Output versi harus menunjukkan NumPy `1.26.x`, Datasets `3.6.0`, dan PyArrow
`17.0.0`. Jangan memperbaiki environment dengan menaikkan NumPy ke 2 karena itu
melanggar constraint runtime RETRO.

Jika belum memiliki `.env`, salin `.env.example` menjadi `.env`. Isi
`HF_MODEL_NAME` dengan path absolut snapshot Qwen yang berisi `config.json`
dan weights. `RANK_ZEPHYR_SNAPSHOT` opsional untuk snapshot reranker Castorini;
jika kosong, worker mengunduh checkpoint pada revision yang dipin. Model BGE-M3
dan Self-RAG juga diunduh bila belum berada di cache.

| Pengaturan | Nilai preset |
|---|---|
| Split QA ITS/UniQA | `test` dari loader dataset; bukan split QA 90/10 |
| Kandidat retrieval | 40 |
| Pool BGE-M3 | union top-40 dense dan top-40 sparse; maksimal 80 chunk |
| Pool RankZephyr | maksimal 40 chunk; window 20, stride 10, 3 window untuk pool penuh |
| Top-k BGE-M3/RankZephyr | 10 |
| Generator bersama | Qwen lokal 4-bit, input maksimum 4096, temperature 0 |
| Output generator bersama / Self-RAG | maksimum 128 token |
| Self-RAG | `selfrag/selfrag_llama2_7b`, `ndocs: 5`, batch generation 1 |
| Batch embedding DiLLeMa / BGE-M3 / Self-RAG / RankZephyr | 8 / 4 / 8 / 8 |
| Batch reranking DiLLeMa | 4 |
| Root indeks | `artifacts/indexes/pipe-retro-90` |

Preset tidak memakai `max_tokens_env`; nilai `HF_MAX_NEW_TOKENS=768` atau
`LLM_MAX_TOKENS=768` dari environment lama tidak mengubah batas 128. Untuk API,
ubah `generator.active: qwen` menjadi `openai` di YAML dan isi `LLM_MODEL`,
`LLM_BASE_URL`, serta `LLM_API_KEY`. Self-RAG tetap memakai generator khususnya.

### Bangun indeks dan lakukan smoke test GPU

Smoke test mengevaluasi dua QA tersedia per bahasa terhadap indeks corpus
lengkap. Output diberi penanda `smoke_test` dan disimpan terpisah dari full run.
Script memeriksa 10 varian, ID QA, error, kesamaan candidate pool, serta jumlah
window RankZephyr. Gunakan direktori output smoke yang kosong.

```bash
rtk proxy bash -lc '
set -euo pipefail
set -a
source .env
set +a
for dataset in its uniqa; do
  .venv/bin/python -m rag_benchmark benchmark \
    --config "configs/experiments/rankify-pipe-retro-90-${dataset}.yaml" \
    --techniques dillema,bge_m3,self_rag,rank_zephyr \
    --stage index \
    --output "artifacts/benchmarks/pipe-retro-90-${dataset}-index"
  .venv/bin/python scripts/smoke_four_techniques.py \
    --config "configs/experiments/rankify-pipe-retro-90-${dataset}.yaml" \
    --output "artifacts/benchmarks/pipe-retro-90-${dataset}-smoke"
done
'
```

### Full run ITS dan UniQA

```bash
rtk proxy bash -lc '
set -euo pipefail
set -a
source .env
set +a
test -f "$HF_MODEL_NAME/config.json"
for dataset in its uniqa; do
  .venv/bin/python -m rag_benchmark benchmark \
    --config "configs/experiments/rankify-pipe-retro-90-${dataset}.yaml" \
    --techniques dillema,bge_m3,self_rag,rank_zephyr \
    --stage all \
    --output "artifacts/benchmarks/pipe-retro-90-${dataset}"
done
'
```

Gunakan `--stage evaluate` bila indeks sudah dibangun, termasuk setelah smoke
test. `--stage all` membangun indeks lalu mengevaluasi. Jika profil API aktif,
hapus pemeriksaan `test -f "$HF_MODEL_NAME/config.json"`.

### Menjalankan keluarga secara terpisah

```bash
bash -lc '
set -euo pipefail
set -a
source .env
set +a
for technique in dillema bge_m3 self_rag rank_zephyr; do
  .venv/bin/python -m rag_benchmark benchmark \
    --config configs/experiments/rankify-pipe-retro-90-its.yaml \
    --techniques "$technique" --stage all \
    --output "artifacts/benchmarks/pipe-retro-90-its-${technique}"
done
'
```

Untuk UniQA, ganti `its` menjadi `uniqa` pada config dan output. Untuk satu
keluarga saja, gunakan satu nilai `--techniques`. Self-RAG mandiri tidak
membutuhkan `HF_MODEL_NAME`. Pilihan CLI mengalahkan daftar `techniques` YAML;
teknik yang dipilih harus memiliki blok konfigurasi aktif. Konfigurasi/model
teknik yang tidak dipilih tidak dimuat. BGE-M3 dan Self-RAG juga mendukung
`index`/`evaluate --technique <nama-varian> --dataset <its|uniqa> --config ...`.
RankZephyr menggunakan `benchmark --techniques rank_zephyr`.

### Background dan log

```bash
rtk proxy bash -lc '
set -euo pipefail
set -a
source .env
set +a
.venv/bin/python -m rag_benchmark benchmark \
  --config configs/experiments/rankify-pipe-retro-90-its.yaml \
  --techniques dillema,bge_m3,self_rag,rank_zephyr \
  --stage all \
  --output artifacts/benchmarks/pipe-retro-90-its-detached \
  --detach
'
rtk proxy tail -f artifacts/benchmarks/pipe-retro-90-its-detached/benchmark.log
```

Jalankan benchmark GPU berurutan. GPU lock dibagi antarproses untuk user OS
yang sama, termasuk jika direktori indeks/output berbeda. Worker vLLM hanya
berjalan selama reranking dan dihentikan sebelum generator jawaban dimuat.
Jika gagal, lihat `rank_zephyr_rerank/worker-diagnostics.json`, `vllm.log`,
dan field `error` pada predictions. Baseline dense tetap dapat menghasilkan
hasil, sehingga selesainya proses saja bukan bukti reranking berhasil.

### Output dan perbandingan

Setiap full run menghasilkan `manifest.json`, `leaderboard.json`,
`leaderboard.csv`, serta 10 folder varian berisi predictions, metrics, dan
manifest. BGE-M3 menulis `bge-m3-ablation.json`, Self-RAG menulis
`self-rag-ablation.json`. Untuk membandingkan dua varian RankZephyr:

```bash
rtk proxy uv run --no-sync python -m rag_benchmark compare-techniques \
  --baseline-run artifacts/benchmarks/pipe-retro-90-its/rank_zephyr_dense/predictions.jsonl \
  --candidate-run artifacts/benchmarks/pipe-retro-90-its/rank_zephyr_rerank/predictions.jsonl \
  --output artifacts/benchmarks/pipe-retro-90-its/rank-zephyr-comparison
```

Perbandingan mensyaratkan dataset, corpus fingerprint, split, dan QA ID yang
sama. Label `controlled_same_checkpoint` hanya diberikan jika fingerprint
generator dan decoding keduanya sama dan tersedia. Perbandingan Self-RAG
dengan generator bersama diberi label `cross_model`; delta kualitas tidak
bisa diatribusikan hanya pada retrieval. Ini juga berlaku pada hasil lama
yang tidak menyimpan identitas generator/decoding lengkap.

## Persyaratan RTX 5080 (RETRO/PipeRAG upstream)

RETRO/PipeRAG dijalankan dari kode upstream `amazon-science/piperag@b6eb158`
yang di-copy apa adanya ke `src/rag_benchmark/techniques/piperag/` (`src/`, `qa/`,
`inference/`, `data/model/`). Patch minimal tercatat di
`src/rag_benchmark/techniques/piperag/PATCHES.md`, tanpa komentar tambahan di kode
upstream. Kode itu berjalan di image Docker
`piperag` (`docker/Dockerfile.piperag`) dengan Python 3.10, `torch 2.13.0+cu132`
(`sm_120`), `transformers 4.21.0` seperti upstream, `pytorch-lightning 1.9.5`,
dan `onnxruntime-gpu 1.27`. Host benchmark tidak lagi memerlukan ONNX Runtime
atau FAISS. Driver NVIDIA minimal 580 (R595+ direkomendasikan) dan NVIDIA
Container Toolkit wajib ada.

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
docker compose build piperag
```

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
tr -d '' < "$MODEL_DIR/retro.json" | sha256sum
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




# NEWEST


sudo apt-get update
sudo apt-get install -y build-essential python3-dev

bash -lc '
set -euo pipefail
set -a
source .env
export CC="$(command -v gcc)"
set +a
for technique in dillema bge_m3 self_rag rank_zephyr; do
  .venv/bin/python -m rag_benchmark benchmark \
    --config configs/experiments/rankify-pipe-retro-90-its.yaml \
    --techniques "$technique" --stage all \
    --output "artifacts/benchmarks/pipe-retro-90-its-${technique}"
done
'