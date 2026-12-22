#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpus.sh
exec "$PY" -u -m torch.distributed.run --standalone --nproc-per-node="$GPUS" -- train.py "$@"
