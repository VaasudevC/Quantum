#!/usr/bin/env bash
# One command for the server (Linux/macOS):   bash run_server.sh            -> full run in the background
#                                              bash run_server.sh quick      -> 5-minute smoke test only
# Progress:  tail -f results/run.log        Stop: kill $(cat results/run.pid)        Restarting resumes; finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
mkdir -p results
echo "== checking that this machine reproduces the campaign exactly =="
.venv/bin/python -m tests.test_matches_campaign
echo "== smoke test (fold 0, seed 0, 60 steps) =="
.venv/bin/python -m qecg.run --quick --workers "${WORKERS:-4}"
if [ "${1:-}" = "quick" ]; then exit 0; fi
W=${WORKERS:-$(( $(nproc) - 1 ))}
echo "== full run with $W workers, in the background =="
nohup .venv/bin/python -m qecg.run --workers "$W" > results/run.log 2>&1 &
echo $! > results/run.pid
echo "started (pid $(cat results/run.pid)). Watch: tail -f results/run.log   Status: .venv/bin/python -m qecg.run --list"
