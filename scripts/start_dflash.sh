#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=dflash-front15-qwen3-vllm
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export CUDA_HOME=/usr/local/cuda-12.9 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs/"$run"
exec 9>"logs/$run/train.lock"
flock -n 9 || { echo 'Trainer already active'; exit 0; }
if nvidia-smi -i 0,1 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>512 {busy=1} END {exit !busy}'; then
    echo "GPU 0 or 1 busy"
    exit 1
fi
setsid .vllm-env/bin/python -u -m scripts.train_dflash --run "$run" "$@" >>"logs/$run.train.log" 2>&1 </dev/null &
echo $! >"logs/$run.pid"
echo "DFlash PID $!"
