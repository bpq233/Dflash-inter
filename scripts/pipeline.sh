#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpus.sh
mkdir -p logs results
exec 9>logs/pipeline.lock
flock -n 9
RUN=${RUN:-mlp-initial}
CONFIG=${CONFIG:-configs/adapter_mlp.yaml}
bash scripts/prepare_data.sh --config "$CONFIG" >logs/prepare.log 2>&1
"$PY" -m unittest discover -s tests -v >logs/tests.log 2>&1

if [[ ! -s checkpoints/smoke-fp16/step-000001/adapter.safetensors ]]; then
    bash scripts/train.sh --config "$CONFIG" --run smoke-fp16 --smoke --steps 1 >logs/smoke-fp16.log 2>&1
fi
if ! "$PY" -c 'import json; d=json.load(open("results/baseline.json"))["shared"]; assert d["examples"] == 100' 2>/dev/null; then
    bash scripts/evaluate.sh --config "$CONFIG" --verify-model --benchmark-samples 12 \
        --output results/baseline.json >logs/baseline.log 2>&1
fi
mkdir -p "logs/$RUN"
if ! rg -q '"kind": "baseline"' "logs/$RUN/events.jsonl" 2>/dev/null; then
    "$PY" -c 'import json,time; d=json.load(open("results/baseline.json"))["shared"]; print(json.dumps(dict(d, kind="baseline", step=0,time=time.time())))' \
        >>"logs/$RUN/events.jsonl"
fi
bash scripts/train.sh --config "$CONFIG" --run "$RUN" "$@" >"logs/$RUN.train.log" 2>&1
