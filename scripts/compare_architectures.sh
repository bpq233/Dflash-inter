#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpus.sh
exec 9>logs/architecture-comparison.lock
flock -n 9
STEPS=${STEPS:-60}
step_id=$(printf '%06d' "$STEPS")
best_mlp=$("$PY" -c 'import json; print(json.load(open("results/experiment-comparison.json"))["best_checkpoint"])')
for name in attention transformer transformer_2; do
    run="pilot-$name"
    if [[ -s "results/$run/quick-$step_id.json" ]]; then
        continue
    fi
    mkdir -p "logs/$run"
    if ! rg -q '"kind": "baseline"' "logs/$run/events.jsonl" 2>/dev/null; then
        "$PY" -c 'import json,time; d=json.load(open("results/baseline.json"))["shared"]; print(json.dumps(dict(d, kind="baseline", step=0,time=time.time())))' \
            >>"logs/$run/events.jsonl"
    fi
    extra=()
    if [[ "$name" != attention ]]; then
        extra=(--init "$best_mlp" --init-mlp-block)
    fi
    bash scripts/train.sh --config "configs/adapter_$name.yaml" --run "$run" \
        --quick-only --steps "$STEPS" "${extra[@]}" >"logs/$run.train.log" 2>&1
done
"$PY" - "$step_id" <<'PY'
import json
import sys
from pathlib import Path
from qwen_adapter.data import atomic_json

step = sys.argv[1]
pilots = {}
for name in ("attention", "transformer", "transformer_2"):
    path = Path("results") / f"pilot-{name}" / f"quick-{step}.json"
    pilots[name] = json.loads(path.read_text())
atomic_json("results/architecture-pilots.json", pilots)
PY
