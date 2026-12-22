#!/usr/bin/env bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ ! ${CUDA_VISIBLE_DEVICES+x} ]]; then
    if command -v nvidia-smi >/dev/null; then
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits             | awk -F ', *' '$2 < 512 {printf "%s%s", sep, $1; sep=","}')
        if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
            echo "No idle CUDA card. Set CUDA_VISIBLE_DEVICES to an available device." >&2
            exit 1
        fi
        export CUDA_VISIBLE_DEVICES
    fi
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -ra SELECTED_GPUS <<< "$CUDA_VISIBLE_DEVICES"
    GPUS=${#SELECTED_GPUS[@]}
else
    GPUS=1
fi
PY=${PYTHON:-.venv/bin/python}
