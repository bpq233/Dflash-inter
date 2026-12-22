#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [[ ! -s data/gsm8k-test.parquet ]]; then
    source=https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet
    if ! curl -fL --max-time 60 "$source" -o data/gsm8k-test.parquet.tmp; then
        curl -fL --max-time 60 "${source/huggingface.co/hf-mirror.com}" -o data/gsm8k-test.parquet.tmp
    fi
    mv data/gsm8k-test.parquet.tmp data/gsm8k-test.parquet
fi
exec "${PYTHON:-.venv/bin/python}" -u -m qwen_adapter.data "$@"
