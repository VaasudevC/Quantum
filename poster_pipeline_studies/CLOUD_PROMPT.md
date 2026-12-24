# Prompt for the Claude Code cloud session (paste everything below the line)

---------------------------------------------------------------------------------------------------------

You are running a long computation in this cloud session, unattended, until 07:00 UTC (12:30 India time). Work in the folder
`poster_pipeline_studies/` of this repository, on the branch you were started on. Read `poster_pipeline_studies/README.md` first.

IMPORTANT RULES
- This VM pauses after a few minutes of inactivity and a paused VM can be reclaimed, which kills background jobs and deletes
  anything not pushed. So: NEVER end your turn while the run is going. Keep issuing tool calls (the status loop below), and
  commit + push results every hour.
- Do not change any code in `qecg/`, any setting in `configs/experiments.json`, or the angle scale. Do not "improve" the
  experiments. If a unit fails, it is logged in `results/runs/FAILED.log`; note it and continue.
- Do not push to `main`. Push only to the current branch. Other sessions may push to this branch too: always `git pull --rebase` before `git push`.

STEPS
1. Setup (in `poster_pipeline_studies/`):
   `python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt`
   Then `.venv/bin/python -m tests.test_matches_campaign` — it must print "REPRODUCED". If it does not, stop and write the output
   to `results/CLOUD_ERROR.md`, commit, push, and stop.
2. Smoke test: `.venv/bin/python -m qecg.run --quick --workers 4` (a few minutes). All units must finish with 0 failed.
3. Start the full run in the background, highest priority first (layers + entanglement, then the selectors):
   `nohup bash -c '.venv/bin/python -m qecg.run --exp layers entanglement --workers 4; .venv/bin/python -m qecg.run --exp selectors --workers 4' > results/run.log 2>&1 &`
4. Status loop — repeat until the run finishes or it is 07:00 UTC:
   - run `sleep 540; bash scripts/status.sh` as ONE command with the Bash timeout set to 600000 ms (10 minutes; the default
     2-minute timeout is too short). Each check keeps the session active;
   - about every 6th check (~hourly): `git add results/runs/rows_* results/runs/FAILED* results/run.log; git commit -m "results: $(date -u +%H:%M) UTC" && git pull --rebase && git push`
     (results/runs holds the finished runs; nothing else needs committing).
   - If `status.sh` says "runner: NOT running" before everything is done and the log shows a crash, restart step 3's command
     (finished units are skipped automatically).
5. At 07:00 UTC, or when everything is done: stop the runner (`pkill -f qecg.run` if still running), then commit and push results.
6. Execute the notebooks so their outputs are saved, and push:
   `cd notebooks && ../.venv/bin/python -c "import nbformat; from nbclient import NotebookClient as C; [ (lambda n: (C(n, timeout=3600, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute(), nbformat.write(n, f)))(nbformat.read(f, 4)) for f in ['01_layers.ipynb', '02_entanglement.ipynb', '04_poster_selectors.ipynb'] ]"`
   (If one notebook fails because its experiment is unfinished, keep the others and note it.)
7. Write `results/CLOUD_SUMMARY.md`: units done per experiment (from `python -m qecg.run --list`), failures, and the main result
   tables copied from the executed notebooks (numbers only, no new interpretation). Commit and push. Then finish.
