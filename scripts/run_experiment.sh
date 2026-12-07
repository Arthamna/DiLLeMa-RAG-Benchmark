#!/usr/bin/env bash
# Run the PipeRAG/RETRO x late chunking experiment (techniques/experiment) on the GPU.
# The counterpart of scripts/run_eval.sh for the modern-transformers port: no Docker needed.
#
# Usage: bash scripts/run_experiment.sh <dataset> <experiment>
#   dataset:    its | uniqa | nq_open
#   experiment: naive_minilm | late_minilm | naive_jina | late_jina | all
#               (a comma-separated list such as late_jina,naive_jina also works)
#
# Environment:
#   STAGE       all (default) | index | evaluate | retrieval | perplexity
#               all        = index + RETRO/PipeRAG QA (+ perplexity when experiment.paper is true)
#               retrieval  = index + retrieval-only evaluation (no RETRO checkpoint needed)
#   DEVICE      cuda (default) | cuda:N | cpu | auto
#   GENERATORS  retro,piperag (default from the config) or one of them
#   LIMIT       first N questions only (smoke test)
#   FORCE       1 rebuilds the indexes even when they are up to date
#   OUTPUT      Default: artifacts/benchmarks/<dataset>_late_chunking
#   CONFIG      Default: configs/experiments/<dataset>_late_chunking.yaml
#   DETACH      1 runs in the background (experiment.log, experiment.pid in OUTPUT)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VARIANTS_ALL="naive_minilm late_minilm naive_jina late_jina"
if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/run_experiment.sh <its|uniqa|nq_open> <${VARIANTS_ALL// /|}|all>" >&2
  exit 2
fi
DATASET="$1"
EXPERIMENT="$2"

case "$DATASET" in
  its|uniqa|nq_open) ;;
  *) echo "Unknown dataset: $DATASET (the experiment evaluates QA datasets: its, uniqa, nq_open)" >&2; exit 2 ;;
esac

CONFIG="${CONFIG:-configs/experiments/${DATASET}_late_chunking.yaml}"
OUTPUT="${OUTPUT:-artifacts/benchmarks/${DATASET}_late_chunking}"
PYTHON="${PYTHON:-.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
STAGE="${STAGE:-all}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

VARIANT_ARGS=()
if [[ "$EXPERIMENT" != "all" ]]; then
  IFS=',' read -r -a requested <<< "$EXPERIMENT"
  for name in "${requested[@]}"; do
    # Variant names come from experiment.variants; the CLI rejects unknown names, this only gives a clear early error.
    if ! grep -Eq "name: *${name}[,}]" "$CONFIG"; then
      echo "Unknown experiment '$name' in $CONFIG (expected: ${VARIANTS_ALL// /, } or all)" >&2
      exit 2
    fi
  done
  VARIANT_ARGS=(--variants "$EXPERIMENT")
fi

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
export PYTHONUNBUFFERED=1
# Fewer allocator fragments for the 8192-token Jina windows.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "$DEVICE" == cuda* ]]; then
  "$PYTHON" - "$DEVICE" <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit(f"DEVICE={sys.argv[1]} but torch {torch.__version__} sees no CUDA GPU. "
             "Check nvidia-smi and the torch build (uv sync --extra hf --extra experiment).")
index = int(sys.argv[1].split(":")[1]) if ":" in sys.argv[1] else 0
props = torch.cuda.get_device_properties(index)
print(f"GPU {index}: {props.name}, {props.total_memory / 2**30:.1f} GiB, torch {torch.__version__}")
PY
fi
"$PYTHON" -c "import faiss, einops" 2>/dev/null || {
  echo "Missing faiss/einops: uv pip install --python $PYTHON -e '.[hf,experiment]'" >&2
  exit 1
}

if [[ "$STAGE" == "all" || "$STAGE" == "evaluate" || "$STAGE" == "perplexity" ]]; then
  MODEL_DIR="$("$PYTHON" -c 'import sys; from pathlib import Path
from rag_benchmark.techniques.experiment.config import ExperimentConfig
print(ExperimentConfig.load(Path(sys.argv[1])).model_dir)' "$CONFIG")"
  if [[ ! -f "$MODEL_DIR/model.ckpt" ]]; then
    echo "RETRO checkpoint not found: $MODEL_DIR/model.ckpt (see RUN.md section 1)." >&2
    echo "Use STAGE=retrieval to evaluate retrieval without the checkpoint." >&2
    exit 1
  fi
fi

COMMON=(--config "$CONFIG" --device "$DEVICE" "${VARIANT_ARGS[@]}")
EVAL_EXTRA=()
[[ -n "${GENERATORS:-}" ]] && EVAL_EXTRA+=(--generators "$GENERATORS")
[[ -n "${LIMIT:-}" ]] && EVAL_EXTRA+=(--limit "$LIMIT")
INDEX_EXTRA=()
[[ "${FORCE:-0}" == "1" ]] && INDEX_EXTRA+=(--force)

CLI=("$PYTHON" -u -m rag_benchmark.techniques.experiment)
COMMANDS=()
case "$STAGE" in
  all)        COMMANDS+=("$(printf '%q ' "${CLI[@]}" all "${COMMON[@]}" --output "$OUTPUT" "${INDEX_EXTRA[@]}" "${EVAL_EXTRA[@]}")") ;;
  index)      COMMANDS+=("$(printf '%q ' "${CLI[@]}" index "${COMMON[@]}" "${INDEX_EXTRA[@]}")") ;;
  evaluate)   COMMANDS+=("$(printf '%q ' "${CLI[@]}" evaluate "${COMMON[@]}" --output "$OUTPUT" "${EVAL_EXTRA[@]}")") ;;
  retrieval)  COMMANDS+=("$(printf '%q ' "${CLI[@]}" index "${COMMON[@]}" "${INDEX_EXTRA[@]}")")
              COMMANDS+=("$(printf '%q ' "${CLI[@]}" evaluate "${COMMON[@]}" --output "$OUTPUT" --retrieval-only "${EVAL_EXTRA[@]}")") ;;
  perplexity) COMMANDS+=("$(printf '%q ' "${CLI[@]}" perplexity "${COMMON[@]}" --output "$OUTPUT")") ;;
  *) echo "Unknown STAGE: $STAGE (all | index | evaluate | retrieval | perplexity)" >&2; exit 2 ;;
esac

SCRIPT="set -euo pipefail
echo \"=== experiment ${EXPERIMENT} on ${DATASET} (stage ${STAGE}, device ${DEVICE}) started \$(date -Is) ===\""
for command in "${COMMANDS[@]}"; do
  SCRIPT+=$'\n'"$command"
done
SCRIPT+=$'\n'"echo \"=== experiment ${EXPERIMENT} on ${DATASET} finished \$(date -Is) ===\""

mkdir -p "$OUTPUT"
if [[ "${DETACH:-0}" == "1" ]]; then
  nohup setsid bash -c "$SCRIPT" > "$OUTPUT/experiment.log" 2>&1 < /dev/null &
  echo $! > "$OUTPUT/experiment.pid"
  echo "Started in the background (pid $(cat "$OUTPUT/experiment.pid")). Log: $OUTPUT/experiment.log"
else
  bash -c "$SCRIPT"
fi
