#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
RUN=${RUN:-transformer-qwen3-long-100m-10ep}
CONFIG=${CONFIG:-configs/transformer_long_context_100m.yaml}
if [[ ! "$RUN" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Invalid run name" >&2
    exit 1
fi
PID_FILE="logs/$RUN.pid"
bash scripts/start_dashboard.sh
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null &&
   ps -p "$(cat "$PID_FILE")" -o args= | grep -Fq -- "train.py --config $CONFIG --run $RUN"; then
    echo "Training PID $(cat "$PID_FILE")"
    exit 0
fi
source scripts/gpus.sh
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ ! -s data/gsm8k-test.parquet ]]; then
    bash scripts/prepare_data.sh --config "$CONFIG" >logs/prepare.log 2>&1
fi
setsid bash scripts/train.sh --config "$CONFIG" --run "$RUN" "$@" >>"logs/$RUN.train.log" 2>&1 </dev/null &
echo $! >"$PID_FILE"
echo "Training PID $(cat "$PID_FILE")"
echo "Dashboard http://127.0.0.1:8865"
