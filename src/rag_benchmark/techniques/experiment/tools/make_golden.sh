#!/usr/bin/env bash
# Build the equivalence golden set (gates G1-G5 in tests/test_equivalence.py).
#
# 1. a legacy interpreter with upstream's library versions (transformers 4.21.0, CPU torch);
# 2. a fixed ITS sample exported by the host environment;
# 3. the *vendored* upstream scripts run on it (tools/golden_legacy.py).
#
# Usage (repository root): bash src/rag_benchmark/techniques/experiment/tools/make_golden.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
WORK="${EXPERIMENT_GOLDEN_DIR:-$ROOT/artifacts/experiment/golden}"
LEGACY="${EXPERIMENT_LEGACY_VENV:-$ROOT/artifacts/experiment/legacy-venv}"
cd "$ROOT"

if [ ! -x "$LEGACY/bin/python" ]; then
  # tokenizers 0.12.1 (required by transformers 4.21.0) has cp310 wheels but no cp311 wheel.
  uv venv --python 3.10 "$LEGACY"
  uv pip install --python "$LEGACY/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.4.0+cpu" "torchvision==0.19.0+cpu" "tokenizers==0.12.1" "transformers==4.21.0" \
    "sentence-transformers==2.2.2" "huggingface_hub<0.26" "einops==0.6.0" "pytorch-lightning==1.9.5" \
    "torchmetrics==0.11.4" "faiss-cpu==1.7.4" "numpy<2" "sentencepiece<0.3" "setuptools<70" requests pandas
fi

.venv/bin/python -m rag_benchmark.techniques.experiment.tools.golden_export --work "$WORK"
"$LEGACY/bin/python" src/rag_benchmark/techniques/experiment/tools/golden_legacy.py --work "$WORK"
echo "golden set: $WORK"
