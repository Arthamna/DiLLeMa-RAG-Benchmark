#!/usr/bin/env bash
# Run one technique on one dataset.
#
# Usage: bash scripts/run_eval.sh <dataset> <technique>
#   dataset:   nq_open | c4_realnewslike | wikipedia_en
#   technique: dillema | retro | piperag
#
# Environment:
#   STAGE   index | evaluate | all. Default: all, except for retro/piperag when the
#           RETRO index for the dataset already exists (then evaluate, so the
#           second technique reuses the index of the first).
#   OUTPUT  Default: artifacts/benchmarks/<dataset>
#   DETACH  1 runs the benchmark in the background (benchmark.log, benchmark.pid in OUTPUT).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/run_eval.sh <nq_open|c4_realnewslike|wikipedia_en> <dillema|retro|piperag>" >&2
  exit 2
fi
DATASET="$1"
TECHNIQUE="$2"

case "$DATASET" in
  nq_open|c4_realnewslike|wikipedia_en) ;;
  *) echo "Unknown dataset: $DATASET" >&2; exit 2 ;;
esac
case "$TECHNIQUE" in
  dillema|retro|piperag) ;;
  *) echo "Unknown technique: $TECHNIQUE" >&2; exit 2 ;;
esac

CONFIG="configs/experiments/${DATASET}.yaml"
OUTPUT="${OUTPUT:-artifacts/benchmarks/${DATASET}}"
PYTHON="${PYTHON:-.venv/bin/python}"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
export PYTHONUNBUFFERED=1

if [[ -z "${STAGE:-}" ]]; then
  STAGE=all
  if [[ "$TECHNIQUE" != "dillema" && -f "artifacts/piperag/${DATASET}/index-manifest.json" ]]; then
    STAGE=evaluate
  fi
fi

echo "=== ${TECHNIQUE} on ${DATASET} (stage ${STAGE}) started $(date -Is) ==="

if [[ "$TECHNIQUE" != "dillema" ]]; then
  "$PYTHON" -m rag_benchmark doctor --config "$CONFIG"
fi

ARGS=(-u -m rag_benchmark benchmark --config "$CONFIG" --techniques "$TECHNIQUE" --stage "$STAGE" --output "$OUTPUT")
if [[ "${DETACH:-0}" == "1" ]]; then
  ARGS+=(--detach)
fi
"$PYTHON" "${ARGS[@]}"

echo "=== ${TECHNIQUE} on ${DATASET} finished $(date -Is) ==="
