#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpus.sh
mkdir -p logs results
exec 9>logs/comparison.lock
flock -n 9
SOURCE_RUN=${SOURCE_RUN:-mlp-initial}
STEPS=${STEPS:-80}
source_checkpoint=$("$PY" -c 'import json,sys; print(json.load(open(f"checkpoints/{sys.argv[1]}/best.json"))["checkpoint"])' "$SOURCE_RUN")
if [[ ! -s "results/$SOURCE_RUN/benchmark-final.json" ]]; then
    bash scripts/evaluate.sh --checkpoint "$source_checkpoint" --limit 12 --benchmark-only --verify-model \
        --output "results/$SOURCE_RUN/benchmark-final.json" >"logs/$SOURCE_RUN.benchmark.log" 2>&1
fi
for name in position acceptance; do
    run="mlp-$name"
    if [[ -f "checkpoints/$run/best.json" ]]; then
        continue
    fi
    mkdir -p "logs/$run"
    if ! rg -q '"kind": "baseline"' "logs/$run/events.jsonl" 2>/dev/null; then
        "$PY" -c 'import json,time; d=json.load(open("results/baseline.json"))["shared"]; print(json.dumps(dict(d, kind="baseline", step=0,time=time.time())))' \
            >>"logs/$run/events.jsonl"
    fi
    bash scripts/train.sh --config "configs/$name.yaml" --run "$run" --steps "$STEPS" \
        --init "$source_checkpoint" >"logs/$run.train.log" 2>&1
done
"$PY" - "$SOURCE_RUN" <<'PY'
import json
import sys
from pathlib import Path
from qwen_adapter.data import atomic_json

experiments = {}
for name in (sys.argv[1], "mlp-position", "mlp-acceptance"):
    checkpoints = Path("checkpoints") / name / "best.json"
    experiments[name] = json.loads(checkpoints.read_text())
best = max(experiments, key=lambda name: experiments[name]["avg_accepted_length"])
atomic_json("results/experiment-comparison.json", dict(best_run=best, best_checkpoint=experiments[best]["checkpoint"],
                                                     experiments=experiments))
PY
