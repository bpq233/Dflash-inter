#!/usr/bin/env bash
# Reproduce three provisional DFlash/Adapter rounds and one strict verification.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.9 OMP_NUM_THREADS=4
export VLLM_NO_USAGE_STATS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=.vllm-env/bin/python
root=results/via-sd-076400-gsm8k100
dest="$root/grouped-3-07-$(date +%Y%m%d-%H%M%S)"
draft=checkpoints/dflash-front15-qwen3-vllm/step-076400
mkdir -p "$dest"
echo "Results in $dest"
pids=()
for i in 0 1; do
    CUDA_VISIBLE_DEVICES="$i" "$py" -u -m scripts.benchmark_cascade \
        --draft "$draft" --out "$dest" --mode grouped --group-rounds 3 \
        --screen-threshold 0.7 --max-new-tokens 2048 --samples 100 \
        --shards 2 --shard "$i" >"$dest/$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES='' "$py" -m scripts.summarize_grouped "$dest"
