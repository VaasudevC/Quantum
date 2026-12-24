# Prompt for EXTRA cloud session 0 of 3 (paste everything below the line into a NEW Claude Code cloud session)

---------------------------------------------------------------------------------------------------------

You are extra worker 0 of 3 in a long unattended computation, running until 06:30 UTC (12:00 India time). Another session is
running the main experiments on this same branch at the same time; you run a separate share of NEW experiments. Work in the
folder `poster_pipeline_studies/` of this repository, on the branch you were started on (`poster-studies`). Read
`poster_pipeline_studies/README.md` first.

IMPORTANT RULES
- This VM pauses after a few minutes of inactivity and a paused VM can be reclaimed, which kills background jobs and deletes
  anything not pushed. So NEVER end your turn while the run is going: keep issuing tool calls (the status loop below), and push
  results every hour.
- Do not change any code in `qecg/`, any setting in `configs/experiments.json`, or the angle scale. Do not "improve" the experiments.
  Failed units are logged in `results/runs/FAILED_*.log`; note them and continue.
- Never push to `main`. Before every push run `git pull --rebase` (other sessions push to this branch too; their files never
  overlap with yours, so the rebase is clean). If a push is rejected, pull --rebase again and retry.
- Only ever `git add` these paths: `results/runs/rows_s0*`, `results/runs/FAILED_s0*`, `results/run_s0.log`, and in the
  last steps the files named there. Never commit other sessions' files or anything else.

STEPS
1. Setup (in `poster_pipeline_studies/`):
   `python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt`
   Then `.venv/bin/python -m tests.test_matches_campaign` — it must print "REPRODUCED". If not, write the output to
   `results/CLOUD_ERROR_s0.md`, commit only that file, push, and stop.
2. Start your share in the background (three stages, most important first):
   `export QECG_TAG=s0; nohup bash -c '.venv/bin/python -m qecg.run --exp controls smalln_replication smalln_mechanism --shard 0/3 --workers 4; .venv/bin/python -m qecg.run --exp layers_extra_seeds entanglement_extra_seeds --shard 0/3 --workers 4; git pull --rebase -q; .venv/bin/python -m qecg.run --exp selectors --shard 0/3 --workers 4' > results/run_s0.log 2>&1 &`
   (QECG_TAG=s0 puts your results in files named `rows_s0...`, so they never clash with other sessions.)
3. Status loop — repeat until all three stages are finished or it is 06:30 UTC:
   - run `sleep 540; QECG_TAG=s0 bash scripts/status.sh --shard 0/3` as ONE command with the Bash timeout set to 600000 ms
     (10 minutes; the default 2-minute timeout is too short). Each check keeps the session active.
   - about every 6th check (~hourly): `git add results/runs/rows_s0* results/run_s0.log; git add results/runs/FAILED_s0* 2>/dev/null; git commit -m "results s0: $(date -u +%H:%M) UTC" && git pull --rebase && git push`
   - If status says "runner: NOT running" before everything is done and the log shows a crash, restart step 2's command
     (finished units are skipped automatically).
4. At 06:30 UTC, or when everything is done: stop your runner (`pkill -f qecg.run`), then commit and push your results as above.
5. You are also the session that executes the notebooks. At about 06:40 UTC run `git pull --rebase` (to get every session's results),
   then execute the five notebooks into a separate folder so nothing clashes with the main session:
   `mkdir -p notebooks/executed && cd notebooks && ../.venv/bin/python -c "import nbformat; from nbclient import NotebookClient as C; [ (lambda n: (C(n, timeout=3600, kernel_name='python3', allow_errors=True, resources={'metadata': {'path': '.'}}).execute(), nbformat.write(n, 'executed/' + f)))(nbformat.read(f, 4)) for f in ['01_layers.ipynb', '02_entanglement.ipynb', '03_small_data_explained.ipynb', '04_poster_selectors.ipynb', '05_small_data_followup.ipynb'] ]"`
   (`allow_errors` keeps going if one experiment is unfinished; note any error cell.)
6. Write `results/CLOUD_SUMMARY_extra.md`: `python -m qecg.run --list` output (all experiments), failures, and the main result tables
   copied from the executed notebooks (numbers only, no new interpretation). Then
   `git add notebooks/executed results/CLOUD_SUMMARY_extra.md && git commit -m "executed notebooks + summary" && git pull --rebase && git push`. Then finish.
