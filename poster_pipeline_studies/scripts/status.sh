#!/usr/bin/env bash
# Prints progress of the background run. Usage: bash scripts/status.sh
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
echo "== $(date -u '+%F %T UTC') =="
$PY -m qecg.run --list "$@" 2>/dev/null
for f in results/run*.log; do [ -f "$f" ] && { echo "-- $f"; tail -n 2 "$f"; }; done
n=$(cat results/runs/FAILED*.log 2>/dev/null | grep -c "^20"); echo "failed units: ${n:-0}"
pgrep -f "qecg.run" >/dev/null && echo "runner: RUNNING" || echo "runner: NOT running"
