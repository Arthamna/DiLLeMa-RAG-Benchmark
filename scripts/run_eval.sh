#!/usr/bin/env bash
# Run one technique on one dataset.
#
# Usage: bash scripts/run_eval.sh <dataset> <technique>
#   dataset:   nq_open | c4_realnewslike | wikipedia_en
#   technique: dillema | retro | piperag
#
# Environment:
#   STAGE   index | evaluate | all. Default: all, with two exceptions that use evaluate:
#           - retro/piperag when the RETRO index for the dataset already exists, so the
#             second technique reuses the index of the first;
#           - dillema on c4_realnewslike/wikipedia_en when an earlier run left resume files
#             in OUTPUT/dillema/_resume for the same Qdrant store, so a restarted run
#             continues where it stopped and does not index again.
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

LM_DATASET=0
if [[ "$DATASET" == "c4_realnewslike" || "$DATASET" == "wikipedia_en" ]]; then
  LM_DATASET=1
fi

# Resume files of an interrupted DiLLeMa perplexity run (see techniques/dillema/perplexity.py).
dillema_resume_matches() {
  local meta
  for meta in "${OUTPUT}/dillema/_resume/contexts.meta.json" "${OUTPUT}/dillema/_resume/scores.meta.json"; do
    if [[ -f "$meta" ]]; then
      "$PYTHON" -c '
import json, os, sys
store = json.load(open(sys.argv[1], encoding="utf-8"))["store"]
url = os.getenv("QDRANT_URL", "").strip()
sys.exit(0 if (store == url if url else not store.startswith("http")) else 1)
' "$meta"
      return
    fi
  done
  return 1
}

if [[ -z "${STAGE:-}" ]]; then
  STAGE=all
  if [[ "$TECHNIQUE" != "dillema" && -f "artifacts/piperag/${DATASET}/index-manifest.json" ]]; then
    STAGE=evaluate
  elif [[ "$TECHNIQUE" == "dillema" && "$LM_DATASET" == "1" ]] && dillema_resume_matches; then
    echo "Resume files found in ${OUTPUT}/dillema/_resume: continuing with STAGE=evaluate."
    STAGE=evaluate
  fi
fi

if [[ "$TECHNIQUE" == "dillema" ]]; then
  if [[ -z "${QDRANT_URL:-}" ]]; then
    if [[ "$LM_DATASET" == "1" ]]; then
      echo "WARNING: QDRANT_URL is empty, so DiLLeMa uses local Qdrant mode. For ${DATASET}, local mode" >&2
      echo "         needs many GB of RAM and seconds per query. Set QDRANT_URL=http://localhost:6333 in .env." >&2
    fi
  elif [[ "$QDRANT_URL" =~ ^http://(localhost|127\.0\.0\.1):6333/?$ ]]; then
    docker compose --profile qdrant up -d qdrant
    for _ in $(seq 1 60); do
      if curl -fsS "${QDRANT_URL%/}/readyz" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    curl -fsS "${QDRANT_URL%/}/readyz" >/dev/null || { echo "Qdrant server at $QDRANT_URL is not ready" >&2; exit 1; }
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
