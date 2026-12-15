#!/bin/bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime_python="$(uv run --no-sync python -m src.services.runtime_setup vllm-python)"

echo "Starting vLLM on GPU1..."
CUDA_VISIBLE_DEVICES=1 "$runtime_python" -m vllm.entrypoints.openai.api_server --model Qwen2.5-VL-7B-Instruct \
    --port 8100 \
    --max-model-len 4096 \
    --trust-remote-code
