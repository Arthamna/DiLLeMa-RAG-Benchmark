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

## Persyaratan RTX 5080

Runtime RETRO/PipeRAG memakai stack Blackwell yang diadaptasi dari
`feat/rankify-50`: PyTorch `2.13.0+cu132`, CUDA 13.2/cuDNN 9, ONNX Runtime GPU
1.27, dan Python 3.11–3.12. RTX 5080 memiliki compute capability 12.0
(`sm_120`). Driver NVIDIA minimal untuk keluarga CUDA 13.x adalah 580; driver
R595 atau lebih baru direkomendasikan untuk toolkit CUDA 13.2.

Verifikasi host sebelum build:

```bash
nvidia-smi
docker run --rm --gpus all \
  nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
```

Sesudah `bash scripts/setup_ubuntu.sh`, script memeriksa versi runtime CUDA,
`sm_120`, provider ONNX CUDA, dan menjalankan alokasi tensor GPU. Perubahan
versi runtime ikut masuk fingerprint, sehingga artifact ONNX lama otomatis
dibangun ulang. Export pertama dapat memakai RAM/VRAM jauh lebih besar daripada
steady-state inference; pastikan tidak ada model lokal lain yang memakai GPU.

Jika instalasi host pernah berhenti dengan `ImportError: libcudart.so.13`, uji
environment dengan PyTorch diimpor sebelum ONNX Runtime:

```bash
uv run --no-sync python - <<'PY'
import torch
import onnxruntime as ort

print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("ONNX Runtime:", ort.__version__)
print("Providers:", ort.get_available_providers())
PY
```

Wheel PyTorch membawa library CUDA 13 yang diperlukan; tidak perlu menyalin
`libcudart.so.13` ke `/usr/lib` atau membuat symlink manual. Urutan import di
atas penting ketika CUDA Toolkit 13 tidak dipasang secara global pada host.

## 1. Menyiapkan checkpoint RETRO di VPS

Weights tidak diunduh otomatis oleh repository dan direktori `models/` diabaikan
Git. RETRO dan PipeRAG harus memakai **file checkpoint yang sama**:

- checkpoint: `models/model.ckpt`
- konfigurasi: `models/retro.json`
- sumber resmi: RETRO commit
  [`6945cdd`](https://github.com/TobiasNorlund/retro/tree/6945cdd53f6472eaad78842c3b9a4a729f677acd)
- Google Drive file ID: `1R53kuW_6uWDCXamQy2AghgeseaIPsAcB`

Arsip upstream berukuran sekitar 6,90 GB. Siapkan sedikitnya 20 GB ruang kosong
untuk menampung arsip dan hasil ekstraksi secara bersamaan:

```bash
df -h .
mkdir -p models
```

### Mengunduh checkpoint

Google Drive memakai halaman konfirmasi untuk file besar, sehingga `curl -L`
langsung dapat menyimpan HTML alih-alih ZIP. Gunakan `gdown`; `uvx` menjalankannya
tanpa menambah dependency ke project:

```bash
uvx --from gdown gdown --continue \
  '1R53kuW_6uWDCXamQy2AghgeseaIPsAcB' \
  --output models/retro-upstream.zip
```

Opsi `--continue` memungkinkan command yang sama dijalankan lagi setelah koneksi
VPS terputus. Jangan lanjut ke ekstraksi sebelum ZIP lolos pemeriksaan:

```bash
unzip -t models/retro-upstream.zip
unzip -Z1 models/retro-upstream.zip | grep -E '(^|/)model\.ckpt$'
```

Ekstrak hanya checkpoint, terlepas dari apakah ZIP menyimpannya di root atau di
subdirektori:

```bash
set -euo pipefail

CHECKPOINT_MEMBER="$(
  unzip -Z1 models/retro-upstream.zip |
    awk -F/ '$NF == "model.ckpt" && !found { print; found = 1 }'
)"

if [ -z "$CHECKPOINT_MEMBER" ]; then
  echo 'model.ckpt tidak ditemukan di dalam ZIP' >&2
  exit 1
fi

unzip -p models/retro-upstream.zip "$CHECKPOINT_MEMBER" \
  > models/model.ckpt.partial
mv models/model.ckpt.partial models/model.ckpt
```

Jika `uvx` tidak tersedia, instal `gdown` ke virtual environment sementara:

```bash
python3 -m venv /tmp/retro-download-venv
/tmp/retro-download-venv/bin/pip install 'gdown>=5,<6'
/tmp/retro-download-venv/bin/gdown --continue \
  '1R53kuW_6uWDCXamQy2AghgeseaIPsAcB' \
  --output models/retro-upstream.zip
```

### Mengunduh konfigurasi dengan `curl`

Ambil `retro.json` langsung dari commit RETRO yang dikunci, bukan dari branch
`main` yang dapat berubah:

```bash
curl --fail --location --show-error \
  --retry 5 --retry-all-errors \
  'https://raw.githubusercontent.com/TobiasNorlund/retro/6945cdd53f6472eaad78842c3b9a4a729f677acd/data/model/retro.json' \
  --output models/retro.json.partial

printf '%s  %s\n' \
  '09e396f61b2e04d31d278d853504433a73beebac0bdcb5c7ee1626104cba3269' \
  'models/retro.json.partial' | sha256sum --check

mv models/retro.json.partial models/retro.json
python3 -m json.tool models/retro.json >/dev/null
```

Upstream tidak menerbitkan checksum checkpoint di README-nya. Setelah unduhan
pertama yang sukses, simpan hash lokal bersama hasil eksperimen agar file yang
sama dapat diverifikasi pada VPS atau run berikutnya:

```bash
test -s models/model.ckpt
test -s models/retro.json
sha256sum models/model.ckpt models/retro.json | tee models/SHA256SUMS.local
sha256sum --check models/SHA256SUMS.local
```

`models/SHA256SUMS.local` juga diabaikan Git karena berada di `models/`. Salin
hash-nya ke penyimpanan hasil/metadata yang persisten. Manifest benchmark akan
merekam SHA-256 checkpoint yang benar-benar dipakai.

Setelah hash tersimpan, arsip 6,90 GB boleh dihapus untuk menghemat ruang:

```bash
rm -- models/retro-upstream.zip
```

Verifikasi nama, permission, dan mount Compose sebelum membangun service:

```bash
ls -lh models/model.ckpt models/retro.json
docker compose config >/dev/null
```

Jika `RETRO_MODEL_DIR` di `.env` diarahkan ke lokasi lain, kedua file tersebut
harus ada di direktori itu. Di dalam container inference keduanya tetap terlihat
sebagai `/models/model.ckpt` dan `/models/retro.json`.

## 2. Setup service dan environment

1. Salin `.env.example` ke `.env`; isi model/kredensial DiLLeMa dan, bila perlu,
   ubah direktori volume Compose.
2. Jalankan `bash scripts/setup_ubuntu.sh`.
3. Jalankan `docker compose up --build -d`.
4. Jalankan `doctor` untuk preset target.
5. Jalankan stage `all` dan simpan output ITS/UniQA di direktori berbeda.

```bash
cp .env.example .env
mkdir -p artifacts/onnx artifacts/indexes artifacts/huggingface
bash scripts/setup_ubuntu.sh
docker compose up --build -d

set -a; source .env; set +a

uv run --no-sync python -m rag_benchmark doctor \
  --config configs/experiments/its.yaml

uv run --no-sync python -m rag_benchmark benchmark \
  --config configs/experiments/its.yaml --stage all \
  --output artifacts/benchmarks/its

uv run --no-sync python -m rag_benchmark benchmark \
  --config configs/experiments/uniqa.yaml --stage all \
  --output artifacts/benchmarks/uniqa
```

Saat `Configure` pertama, inference memuat checkpoint, mengekspor ONNX, lalu
memeriksa parity PyTorch–ONNX sebelum QA dimulai. Error `Add ... LeftShape
{1,1,1,64}, RightShape {1,1,65,65}` menandakan image lama yang masih memakai
KV-cache parity check sebelum perbaikan isolasi state. Rebuild dan recreate hanya
service inference, lalu pastikan simbol perbaikannya tersedia:

```bash
docker compose build inference
docker compose up -d --force-recreate inference
docker compose exec inference /opt/venv/bin/python -c \
  'from rag_benchmark.techniques.retro.onnx_runtime import clone_past_key_values; print("KV-cache fix loaded")'
```

Artifact ONNX dari Configure yang gagal tidak memiliki manifest valid dan akan
ditimpa otomatis pada percobaan berikutnya; tidak perlu menghapus checkpoint.

Selisih kernel FP32 yang sangat kecil dapat berbeda antar-generasi GPU. Parity
tetap mewajibkan token argmax yang sama, dengan batas absolut default `0.002`
untuk encoder dan decoder. Nilainya direkam dalam manifest dan dapat diatur di
`.env` melalui `RETRO_ONNX_ENCODER_ATOL` dan `RETRO_ONNX_DECODER_ATOL`. Jangan
menaikkan nilai tersebut hanya untuk melewati perbedaan token (`token_equal=false`).

Untuk hanya pasangan terkontrol:

```bash
uv run --no-sync python -m rag_benchmark benchmark \
  --config configs/experiments/its.yaml --stage all \
  --techniques retro,piperag \
  --output artifacts/benchmarks/its-retro-piperag
```

### Batas memori GPU 16 GB

Run resmi memakai fase GPU yang tidak saling tumpang tindih:

1. service inference RETRO/PipeRAG di-unload;
2. DiLLeMa menyelesaikan retrieval dan reranking;
3. embedder/reranker dilepas dan cache CUDA dikosongkan;
4. generator lokal dimuat dan menyelesaikan generasi;
5. generator dilepas, kemudian RETRO/PipeRAG memakai checkpoint bersama;
6. service inference di-unload lagi setelah evaluasi.

Default konservatif untuk RTX 5080 16 GB adalah `EMBED_BATCH_SIZE=8`,
`RERANK_BATCH_SIZE=4`, dan
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Ubah di `.env`, lalu pastikan
variabel diekspor sebelum proses detach dibuat:

```bash
set -a; source .env; set +a
```

Inference RETRO membutuhkan model PyTorch untuk membuat cache awal, sedangkan
token berikutnya diproses oleh ONNX Runtime. Agar dua salinan bobot tidak menetap
di GPU yang sama, default Compose adalah:

```dotenv
RETRO_BOOTSTRAP_DEVICE=cpu
RETRO_ORT_ARENA_EXTEND_STRATEGY=kNextPowerOfTwo
RETRO_ORT_ARENA_SHRINK_INTERVAL=64
```

Pengaturan pertama menyimpan model bootstrap PyTorch di RAM CPU dan membiarkan
ONNX Runtime menjadi satu-satunya pemilik bobot di GPU. Arena geometrik memberi
ruang yang dapat dipakai ulang saat KV cache bertambah sedikit demi sedikit;
shrink terjadwal mengembalikan region pertumbuhan yang sudah tidak digunakan
setiap 64 token. Kombinasi ini menghindari akumulasi region berbeda untuk hampir
seribu bentuk KV cache pada window 1.024 token. Nilai `0` menonaktifkan shrink.
Setelah mengubah pengaturan atau kode inference, recreate image:

```bash
docker compose build inference
docker compose up -d --force-recreate inference
```

Jangan mengubah `RETRO_BOOTSTRAP_DEVICE` kembali ke `cuda` pada GPU 16 GB kecuali
hasil `nvidia-smi` menunjukkan ruang cukup untuk model PyTorch, dua session ONNX,
dan KV cache sekaligus. Bootstrap CPU dapat menambah sedikit latency awal; nilainya
berlaku sama bagi RETRO dan PipeRAG sehingga pasangan evaluasinya tetap terkontrol.

Runtime vendor juga memakai jalur cached-attention bounded-memory. Jalur upstream
awalnya membangun positional bias dan causal mask penuh `L x L` pada setiap token,
meskipun cached decoder hanya memakai baris terakhir. Runtime lokal menghitung baris
`1 x L` tersebut secara langsung dengan nilai yang sama. Jika log lama menunjukkan
OOM pada node `positional_bias/Transpose`, rebuild image inference. Hash runtime akan
membuat artifact ONNX lama diekspor ulang otomatis; jangan menyalin kembali manifest
ONNX dari image/run sebelumnya.

Jika decoder masih gagal, error baru mencantumkan `seq_len`, strategi arena,
interval shrink, dan `cuda_memory.free_mb`. Periksa nilai tersebut di log service
inference; nilai mendekati nol membuktikan capacity exhaustion, sedangkan kegagalan
pada sequence pendek dengan ruang besar mengarah ke masalah kernel/shape.

Satu lock `artifacts/.benchmark-gpu.lock` mencegah dua benchmark dari direktori
output berbeda memakai GPU secara bersamaan. Lock dilepas otomatis ketika proses
selesai atau mati. Ini tidak dapat menghentikan proses lama yang dijalankan
sebelum mekanisme lock tersedia; identifikasi proses tersebut dengan
`nvidia-smi` dan `ps -fp <PID>` sebelum menghentikannya.

### Menjalankan benchmark secara detach

Load `.env` ke environment shell terlebih dahulu karena proses background mewarisi
environment saat command dijalankan. Setelah itu tambahkan `--detach` (atau `-d`):

```bash
set -a; source .env; set +a

uv run --no-sync python -m rag_benchmark benchmark \
  --config configs/experiments/its.yaml --stage all \
  --output artifacts/benchmarks/its --detach
```

Command langsung kembali dengan PID serta path log. Pantau proses dan output dengan:

```bash
cat artifacts/benchmarks/its/benchmark.pid
ps -fp "$(cat artifacts/benchmarks/its/benchmark.pid)"
tail -f artifacts/benchmarks/its/benchmark.log
```

Untuk menghentikan run secara normal, kirim `SIGTERM` ke PID yang tercatat:

```bash
kill -TERM "$(cat artifacts/benchmarks/its/benchmark.pid)"
```

Satu direktori output hanya boleh memiliki satu proses detach aktif. Gunakan direktori
output lain untuk run paralel; PID yang sudah tidak aktif akan digantikan pada run baru.

### Memulihkan permission index dari versi lama

Jika index pernah dibuat oleh container sebelum host menyiapkan direktori manifest,
direktori `artifacts/indexes/retro` dapat dimiliki `root` dan menghasilkan
`PermissionError` saat menulis `index-manifest.json`. Pulihkan ownership—jangan gunakan
`chmod 777`:

```bash
sudo chown -R "$(id -u):$(id -g)" artifacts/indexes/retro
chmod -R u+rwX artifacts/indexes/retro
```

Index FAISS yang sudah selesai tidak perlu dihapus. Jalankan kembali command benchmark;
service retrieval akan memakai cache index di disk lalu host menulis manifest yang tadi
gagal. Versi runner saat ini membuat direktori manifest sebagai user host sebelum build
index dimulai, sehingga ownership conflict ini tidak terulang pada direktori baru.

## 3. Acceptance full-run

- `docker compose ps` menunjukkan dua service sehat; hanya inference memakai GPU.
- Jumlah record prediksi sama dengan jumlah QA terjadwal dan error rate nol.
- Dua run dengan seed/config sama menghasilkan prediksi identik.
- RETRO fresh dan PipeRAG tanpa staleness cocok token/NLL dalam toleransi.
- `paper/pareto.{json,csv,png}` tersedia dan manifest mencatat seluruh hash.

Checkpoint upstream dominan Inggris dan tidak di-fine-tune pada ITS/UniQA;
kualitas Indonesia/Italia yang rendah harus dicatat sebagai keterbatasan model.
