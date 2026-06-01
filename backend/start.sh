#!/bin/bash
# Start HybridMVS backend with correct cuDNN library path
export LD_LIBRARY_PATH="/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/nvidia/cudnn/lib:/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/nvidia/cublas/lib:/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$SCRIPT_DIR"
exec "$PROJECT_DIR/venv/bin/python" app.py
