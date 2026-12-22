#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PID_FILE=logs/dashboard.pid
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null &&
   curl -fsS --max-time 2 http://127.0.0.1:8865/api/runs >/dev/null; then
    echo "Dashboard PID $(cat "$PID_FILE")"
    exit 0
fi
if ss -H -ltn '( sport = :8865 )' | awk 'END {exit !NR}'; then
    echo "Port 8865 is already in use." >&2
    ss -ltnp '( sport = :8865 )'
    exit 1
fi
setsid "${DASHBOARD_PYTHON:-python3}" -u dashboard/server.py >logs/dashboard.log 2>&1 </dev/null &
echo $! > "$PID_FILE"
