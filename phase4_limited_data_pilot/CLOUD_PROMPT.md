# Cloud prompt: finish the few-patients study

Start a session at claude.ai/code with the repo `VaasudevC/Quantum` and the branch `limited-data-pilot`, then paste everything below the line.

---

You are finishing a pre-planned experiment. Work only in the folder `phase4_limited_data_pilot/` on the branch `limited-data-pilot`. Read `README.md` and `PLAN.md` there first.

RULES
- Do not change any code in `pilot/`, the rule in `PLAN.md`, the questions, the sizes or the angle scale. Do not try to improve the results.
- Never use `--half vault` and never create `CONFIRM.json`. Those patients are locked for a later test.
- This machine pauses when idle, and unpushed files can be lost. Do not end your turn while the run is going. Keep checking, and push about every 30 minutes.
- Push only to `limited-data-pilot`, never to `main`. Run `git pull --rebase` before each push.

STEPS
1. Set up and check:
   `cd phase4_limited_data_pilot && python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/python -m tests.test_pilot`
   It must end with `ALL OK`. If not, write the output to `results/CLOUD_ERROR.md`, push that file and stop.
2. Start the run in the background. The first round is already in the repo and is skipped automatically:
   `PILOT_TAG=cloud_ nohup .venv/bin/python -m pilot.run --study small --workers 4 > results/small_cloud.log 2>&1 &`
3. Repeat until the log says every unit is done:
   - `sleep 540; tail -n 2 results/small_cloud.log` as one command, with the Bash timeout set to 600000 ms.
   - About every third check: `git add results/small results/small_cloud.log && git commit -m "phase 4: partial results" && git pull --rebase && git push`
   - If the process has died, run step 2 again. Finished units are kept.
4. Check it is complete: `.venv/bin/python -m pilot.run --study small --list` must say `5760/5760 finished`. If units failed, read `results/small/FAILED_*.log`, run step 2 once more, and report what still fails.
5. Build the results: `.venv/bin/python scripts/execute_notebooks.py 05_small_data_results`
6. Write `results/CLOUD_SUMMARY.md` with these tables copied from the notebook: average AUC per question and size, the comparison table with intervals, and the GO table. Then write three plain sentences: is there a GO, does the circuit beat its no-CNOT version, and does it beat the same-size model (`quad`) and XGBoost on the same 32 inputs. Report numbers as they are, and do not use the word "advantage" unless the GO table says True.
7. Commit the notebook, the summary and the results, pull with rebase, push, and finish with those three sentences.
