#!/usr/bin/env bash
# Prints progress of the background run. Usage: bash scripts/status.sh
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
echo "== $(date -u '+%F %T UTC') =="
$PY -m qecg.run --list 2>/dev/null
tail -n 3 results/run.log 2>/dev/null
[ -f results/runs/FAILED.log ] && echo "failed units: $(grep -c '^20' results/runs/FAILED.log)"
pgrep -f "qecg.run" >/dev/null && echo "runner: RUNNING" || echo "runner: NOT running"
