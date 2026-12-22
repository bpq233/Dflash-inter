#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpus.sh
if [[ ${1:-} == --sharded ]]; then
    shift
    exec "$PY" -u -m qwen_adapter.evaluate --sharded "$@"
fi
exec "$PY" -u -m torch.distributed.run --standalone --nproc-per-node="$GPUS" -m -- qwen_adapter.evaluate "$@"
