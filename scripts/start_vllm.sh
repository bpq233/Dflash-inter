#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
RUN=${RUN:-transformer-qwen3-vllm-native-10ep}
CONFIG=${CONFIG:-configs/transformer_vllm_native.yaml}
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]]
PID_FILE="logs/$RUN.pid"
if [[ -f "$PID_FILE" ]] && ps -p "$(cat "$PID_FILE")" -o args= | grep -Fq -- "--run $RUN"; then
    echo "Training supervisor PID $(cat "$PID_FILE")"
    exit 0
fi
bash scripts/start_dashboard.sh
source scripts/gpus.sh
PY=${PYTHON:-.vllm-env/bin/python}
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1
# Avoid prolonged Arrow allocations when reading token data under host memory pressure.
export ARROW_DEFAULT_MEMORY_POOL="${ARROW_DEFAULT_MEMORY_POOL:-system}"
export PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF
setsid "$PY" -u -m qwen_adapter.vllm_training --config "$CONFIG" --run "$RUN" "$@" >>"logs/$RUN.train.log" 2>&1 </dev/null &
echo $! >"$PID_FILE"
echo "Training supervisor PID $(cat "$PID_FILE")"
echo "Dashboard http://127.0.0.1:8865"
