#!/usr/bin/env bash
# RETRO-ICL (techniques/experiment_2): RETRO retrieval + DiLLeMa prompt + swappable instruct generator.
# Two steps, every dataset and every variant in one call each:
#
#   bash scripts/run_retro_icl.sh index      # step 1: FAISS indexes (no LLM, no RETRO checkpoint)
#   bash scripts/run_retro_icl.sh evaluate   # step 2: answers + metrics per (dataset, variant, k)
#
# Variant names are <chunking>_<encoder>:
#   naive_minilm  RETRO's own retrieval: each 64-token chunk embedded on its own with all-MiniLM-L6-v2
#   late_minilm   late chunking, same MiniLM encoder (only the chunk embeddings differ from naive_minilm)
#   late_jina     late chunking, paper setup (jina-embeddings-v2-small-en, 8192-token windows)
# Chunk boundaries (T5, 64 tokens) and the evidence text given to the LLM are the same for every variant.
#
# Environment:
#   DATASETS  space-separated, default "its nq_open" (uniqa also works)
#   VARIANTS  comma-separated, default "naive_minilm,late_minilm,late_jina"
#   K         comma-separated retro_icl k values, default from the config (2,4,8)
#   PROFILE   generator profile, default from the DiLLeMa config (qwen); qwen_small for A4
#   LIMIT     first N questions only (smoke test)
#   DEVICE    cuda (default) | cuda:N | cpu | auto
#   FORCE     1 rebuilds the indexes even when they are up to date (index step only)
#   OUTPUT_ROOT  default artifacts/experiment_2 -> results in OUTPUT_ROOT/<dataset>/<technique>/
#   DETACH    1 runs in the background (log and pid in OUTPUT_ROOT)
# Needs HF_MODEL_NAME (and HF_MODEL_NAME_SMALL for PROFILE=qwen_small) for the evaluate step; .env is sourced.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -ne 1 || ( "$1" != "index" && "$1" != "evaluate" ) ]]; then
  echo "Usage: bash scripts/run_retro_icl.sh <index|evaluate>   (see the header for DATASETS, VARIANTS, K, PROFILE, LIMIT)" >&2
  exit 2
fi
STEP="$1"
DATASETS="${DATASETS:-its nq_open}"
VARIANTS="${VARIANTS:-naive_minilm,late_minilm,late_jina}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-artifacts/experiment_2}"
PYTHON="${PYTHON:-.venv/bin/python}"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Early checks with clear messages (the CLI would fail later, after loading models).
for dataset in $DATASETS; do
  config="configs/experiments/${dataset}_retro_icl.yaml"
  [[ -f "$config" ]] || { echo "Config not found: $config (datasets: its, uniqa, nq_open)" >&2; exit 2; }
  IFS=',' read -r -a requested <<< "$VARIANTS"
  for name in "${requested[@]}"; do
    grep -Eq "name: *${name}[,}]" "$config" || { echo "Unknown variant '$name' in $config" >&2; exit 2; }
  done
  source_dir="$("$PYTHON" -c 'import sys, yaml; from pathlib import Path
p = Path(sys.argv[1]); print((p.parent / yaml.safe_load(p.read_text())["source"]).resolve())' "$config")"
  [[ -e "$source_dir" ]] || { echo "Dataset source for $dataset not found: $source_dir (see RUN.md, dataset download)" >&2; exit 2; }
done
if [[ "$STEP" == "evaluate" ]]; then
  profile="${PROFILE:-}"
  if [[ -z "$profile" || "$profile" == "qwen" ]]; then
    [[ -n "${HF_MODEL_NAME:-}" ]] || { echo "HF_MODEL_NAME is not set (main generator, same as the DiLLeMa run)" >&2; exit 2; }
  elif [[ "$profile" == "qwen_small" ]]; then
    [[ -n "${HF_MODEL_NAME_SMALL:-}" ]] || { echo "HF_MODEL_NAME_SMALL is not set (Qwen instruct ~0.5B)" >&2; exit 2; }
  fi
  if [[ -n "${RAG_GENERATOR_PROFILE:-}" && -n "$profile" && "$RAG_GENERATOR_PROFILE" != "$profile" ]]; then
    echo "RAG_GENERATOR_PROFILE=$RAG_GENERATOR_PROFILE conflicts with PROFILE=$profile; unset one of them" >&2
    exit 2
  fi
fi

CLI=("$PYTHON" -u -m rag_benchmark.techniques.experiment_2)
SCRIPT="set -euo pipefail"
for dataset in $DATASETS; do
  config="configs/experiments/${dataset}_retro_icl.yaml"
  args=(--config "$config" --device "$DEVICE" --variants "$VARIANTS")
  if [[ "$STEP" == "index" ]]; then
    [[ "${FORCE:-0}" == "1" ]] && args+=(--force)
    command=("${CLI[@]}" index "${args[@]}")
  else
    args+=(--output "$OUTPUT_ROOT/$dataset" --generators retro_icl)
    [[ -n "${K:-}" ]] && args+=(--k "$K")
    [[ -n "${PROFILE:-}" ]] && args+=(--generator-profile "$PROFILE")
    [[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")
    command=("${CLI[@]}" evaluate "${args[@]}")
  fi
  SCRIPT+=$'\n'"echo \"=== retro_icl ${STEP} ${dataset} [${VARIANTS}] started \$(date -Is) ===\""
  SCRIPT+=$'\n'"$(printf '%q ' "${command[@]}")"
done
SCRIPT+=$'\n'"echo \"=== retro_icl ${STEP} finished \$(date -Is) ===\""

mkdir -p "$OUTPUT_ROOT"
if [[ "${DETACH:-0}" == "1" ]]; then
  log="$OUTPUT_ROOT/retro_icl_${STEP}.log"
  nohup setsid bash -c "$SCRIPT" > "$log" 2>&1 < /dev/null &
  echo $! > "$OUTPUT_ROOT/retro_icl_${STEP}.pid"
  echo "Started in the background (pid $(cat "$OUTPUT_ROOT/retro_icl_${STEP}.pid")). Log: $log"
else
  bash -c "$SCRIPT"
fi
