#!/bin/bash
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-http://hf-mirror.com}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ==================== Configuration ====================

MODEL="${MODEL:-gpt-4o-mini}"
BASE_URL="${BASE_URL:-http://localhost:7777/v1}"
API_KEY="${API_KEY:-}"
SERPER_API_KEY="${SERPER_API_KEY:-}"
RETRIEVE_MODE="${RETRIEVE_MODE:-claim}"
NUM_RESULTS="${NUM_RESULTS:-10}"
USE_GRAPH_GUIDED="${USE_GRAPH_GUIDED:-true}"
DIAMETER_THRESHOLD="${DIAMETER_THRESHOLD:-3}"
RESUME_FROM="${RESUME_FROM:-}"
MAX_WORKERS="${MAX_WORKERS:-20}"

# ==================== Dataset Selection ====================
# Uncomment one of the following dataset configurations:

# --- FastFact-Bench ---
INPUT_FILE="${SCRIPT_DIR}/benchmarks/fastfact-bench/fastfact-bench_for_eval.jsonl"
OUTPUT_DIR="${SCRIPT_DIR}/results/fastfact-bench/element_graph_guided_${MODEL}"

# --- Adj Benchmark ---
# INPUT_FILE="${SCRIPT_DIR}/benchmarks/adj/adj_illusory_sentence_labels.jsonl"
# OUTPUT_DIR="${SCRIPT_DIR}/results/adj/element_graph_guided_${MODEL}"

# --- Materials/Catalyst Benchmark ---
# INPUT_FILE="${SCRIPT_DIR}/benchmarks/materials/selected_samples_opt_sentence_labels.jsonl"
# OUTPUT_DIR="${SCRIPT_DIR}/results/materials/element_graph_guided_${MODEL}"

# ==================== Execute ====================

echo "Input:  ${INPUT_FILE}"
echo "Output: ${OUTPUT_DIR}"
echo "Model:  ${MODEL}"
echo "Complexity-Aware: ${USE_GRAPH_GUIDED} (delta=${DIAMETER_THRESHOLD})"
echo ""

python "${SCRIPT_DIR}/src/workflow.py" \
    --file          "${INPUT_FILE}" \
    --output_dir    "${OUTPUT_DIR}" \
    --model         "${MODEL}" \
    --base_url      "${BASE_URL}" \
    --api_key       "${API_KEY}" \
    --serper_api_key "${SERPER_API_KEY}" \
    --retrieve_mode  ${RETRIEVE_MODE} \
    --num_results    ${NUM_RESULTS} \
    --use_graph_guided  ${USE_GRAPH_GUIDED} \
    --diameter_threshold ${DIAMETER_THRESHOLD} \
    --max_workers    ${MAX_WORKERS} \
    ${RESUME_FROM:+--resume_from ${RESUME_FROM}} \
    "$@"

# ==================== Check Results ====================

echo ""
echo "========== Results =========="
for f in "${OUTPUT_DIR}"/step*.jsonl; do
    [ -f "$f" ] && echo "  $(basename "$f"): $(wc -l < "$f") lines"
done

if [ -f "${OUTPUT_DIR}/token_usage.json" ]; then
    echo ""
    echo "Token Usage:"
    cat "${OUTPUT_DIR}/token_usage.json"
fi

echo ""
echo "========== Done =========="
