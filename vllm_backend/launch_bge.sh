#!/usr/bin/env bash
set -euo pipefail

# Simple launcher for BGE-M3 embedding service with vLLM (OpenAI-compatible).
export CUDA_VISIBLE_DEVICES=0


MODEL_PATH="${MODEL_PATH:-BAAI/bge-m3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8016}"
GPU_MEM_UTILIZATION="${GPU_MEM_UTILIZATION:-0.9}"

echo "Starting vLLM OpenAI server for model: ${MODEL_PATH}"
echo "Host: ${HOST}, Port: ${PORT}, GPU mem util: ${GPU_MEM_UTILIZATION}"

python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --task embedding \
  --host "${HOST}" \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM_UTILIZATION}"

