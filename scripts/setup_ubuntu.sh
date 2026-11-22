#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv tidak ditemukan. Instal dari https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv python install

if [[ "${INSTALL_QUANTIZED:-1}" == "1" ]]; then
  uv sync --locked --extra api --extra dev --extra hf --extra quantized --extra paper --extra inference --extra bge-m3 --extra self-rag
else
  uv sync --locked --extra api --extra dev --extra hf --extra paper --extra inference --extra bge-m3 --extra self-rag
fi

uv run --no-sync python - <<'PY'
import datasets
import numpy
import pyarrow
import torch
# ONNX Runtime's CUDA wheel relies on the CUDA/cuDNN libraries bundled with
# PyTorch when the host does not have a system-wide CUDA toolkit.  PyTorch must
# therefore be imported first so those shared libraries are preloaded.
import onnxruntime as ort

if tuple(int(value) for value in numpy.__version__.split(".")[:2]) >= (2, 0):
    raise SystemExit(f"Runtime bersama harus memakai NumPy 1.x, ditemukan {numpy.__version__}.")
if pyarrow.__version__ != "17.0.0" or datasets.__version__ != "3.6.0":
    raise SystemExit(
        "Versi data runtime tidak sesuai lockfile: "
        f"datasets={datasets.__version__}, pyarrow={pyarrow.__version__}."
    )
print("NumPy:", numpy.__version__)
print("Datasets:", datasets.__version__)
print("PyArrow:", pyarrow.__version__)

if not torch.cuda.is_available():
    print("CUDA tidak terdeteksi; pipeline akan memakai CPU.")
    raise SystemExit(0)

capability = torch.cuda.get_device_capability(0)
architecture = f"sm_{capability[0]}{capability[1]}"
architectures = torch.cuda.get_arch_list()
if not str(torch.version.cuda).startswith("13.2"):
    raise SystemExit(f"CUDA runtime PyTorch harus 13.2, ditemukan {torch.version.cuda}.")
if architecture not in architectures:
    raise SystemExit(
        f"GPU memerlukan {architecture}, tetapi wheel PyTorch hanya mendukung {architectures}."
    )
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit(f"ONNX Runtime tidak menyediakan CUDAExecutionProvider: {ort.get_available_providers()}")

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", capability)
print("Wheel architectures:", architectures)
print("ONNX Runtime:", ort.__version__)
print("ONNX providers:", ort.get_available_providers())
print("CUDA smoke test:", torch.ones(1, device="cuda"))
PY
echo "Setup selesai. Jalankan command project dengan: uv run --no-sync <command>"
echo "Jalankan service RETRO/PipeRAG dengan: docker compose up --build -d"
echo "Untuk RankZephyr, jalankan: bash scripts/setup_rank_zephyr_ubuntu.sh (empat teknik lokal tidak memerlukan Docker/Java)."
