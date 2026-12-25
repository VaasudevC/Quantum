# Cloud summary: main session (layers, entanglement, selectors)

Written 2026-12-25 07:48 UTC on branch `poster-studies`. This session followed `CLOUD_PROMPT.md` (steps 1–5 and 7; step 6, executing
the notebooks, was done by another session at your request). No code in `qecg/`, no setting in `configs/experiments.json` and no angle
scale was changed.

## Checks

* Step 1: `python -m tests.test_matches_campaign` printed **REPRODUCED: matches the campaign to 1e-6** (18:55 UTC, 24 Dec).
* Step 2: smoke test `--quick`: **11/11 done, 0 failed** (18:57 UTC).

## Units done per experiment (`python -m qecg.run --list`, all sessions' rows)

```
layers           570 done /   570
entanglement      90 done /    90
selectors        945 done /   945
smalln_replication   195 done /   195
smalln_mechanism   465 done /   465
controls          20 done /    20
layers_extra_seeds   300 done /   300
entanglement_extra_seeds    60 done /    60
```

All experiments are complete: 2645 unique units, none missing. `results/runs/` holds 2728 rows: 83 units were computed twice, by this
session and a sharded session at the same time (40 vqc, 20 pm_quad, 8 lr, 8 lr2, 7 xgb). Each pair gives an identical test AUC.
`qecg.analysis.load_rows` keeps one row per unit id. 903 rows are from this session (`rows_vm_*.jsonl`); the rest are from the sharded
sessions s0, s1 and s2 (`rows_s*`).

## Failures

* Failed units: **0**. No `FAILED*.log` exists in `results/runs/` from any session.

## Run log (this session)

| time (UTC) | event |
|---|---|
| 24 Dec 18:57 | full run started: layers + entanglement (660 units), then selectors |
| 25 Dec 01:02 | entanglement finished (90/90) |
| 25 Dec ~02:16 | runner killed by a restart of this session's worker; restarted at 02:17 with the step 3 command (finished units skipped; no rows lost, all rows valid JSON) |
| 25 Dec 03:22 | runner restarted once more so it would skip units already finished by the sharded sessions (layers and selectors share unit ids) |
| 25 Dec 04:58 | layers finished (570/570); selectors started |
| 25 Dec 05:39 | runner restarted to skip selector units finished by the sharded sessions (320 left) |
| 25 Dec ~07:45 | selectors finished (945/945, counting all sessions); runner exited normally |

The run continued past 07:00 UTC at your request, to finish the selectors.

Two notes on `results/run.log`:

* `git pull --rebase --autostash` replaced the log file while the runner was writing to it. From 21:00 UTC onwards the log was copied from the
  runner's open file before each commit, so its contents are complete up to the last copy.
* The final progress lines of the last run (after 07:38 UTC) were not captured, because the process exited between copies. All 320 of its
  units are in `rows_vm_387[5-8].jsonl`.

## Result tables (copied from the executed notebooks)

**Read first.** The notebooks in `notebooks/executed/` were run by another session at **06:40 UTC**, on the results up to commit
`0bb86e8`. At that point **selectors was 653/945**; layers and entanglement were complete. So:

* the tables from notebook 04, and the non-`l1`/`consensus_tuned` rows of notebook 02, use an unfinished selectors experiment;
* `results/CLOUD_SUMMARY_extra.md` describes a filter in notebook 01 that leaves out finished layer runs stored under the `selectors`
  label.

Re-running notebooks 01, 02 and 04 now would give the tables on the complete data. Below, the numbers are copied unchanged, with no new
interpretation. Values are mean test AUC unless the column says otherwise.

### 01_layers.ipynb

**1. What changes with each layer**

|  | layers | circuit_params | readout_params | total_params | features_design_A | features_design_B |
|---|---|---|---|---|---|---|
| 0 | 1 | 24 | 9 | 33 | 8 | 8 |
| 1 | 2 | 40 | 9 | 49 | 8 | 16 |
| 2 | 3 | 56 | 9 | 65 | 8 | 24 |
| 3 | 4 | 72 | 9 | 81 | 8 | 32 |

**2. Results**

```
359 VQC runs
```

**2. Results**

|  | L | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| selector | design |  |  |  |  |
| consensus_tuned | A repeat (8 features) | 0.9279 | 0.9321 | 0.9325 | 0.9338 |
| consensus_tuned | B sequential (8 per layer) | 0.9291 | 0.9392 | 0.9458 | 0.9503 |
| l1 | A repeat (8 features) | 0.9271 | 0.9300 | 0.9299 | 0.9310 |
| l1 | B sequential (8 per layer) | 0.9274 | 0.9399 | 0.9456 | 0.9512 |

**3. Does each extra layer help? (paired tests)**

|  | selector | design | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | consensus_tuned | A repeat (8 features) | 2 vs 1 layers | 0.9321 | 0.9279 | 0.0042 | 0.0030 | 0.0060 | 5 | 0.0080 | A better |
| 1 | consensus_tuned | A repeat (8 features) | 3 vs 1 layers | 0.9325 | 0.9279 | 0.0046 | 0.0030 | 0.0063 | 5 | 0.0080 | A better |
| 2 | consensus_tuned | A repeat (8 features) | 3 vs 2 layers | 0.9325 | 0.9321 | 0.0003 | -0.0006 | 0.0016 | 3 | 1.0000 | same (within ±0.005) |
| 3 | consensus_tuned | A repeat (8 features) | 4 vs 1 layers | 0.9338 | 0.9279 | 0.0058 | 0.0038 | 0.0080 | 5 | 0.0080 | A better |
| 4 | consensus_tuned | A repeat (8 features) | 4 vs 3 layers | 0.9338 | 0.9325 | 0.0013 | 0.0004 | 0.0022 | 5 | 0.0108 | A better |
| 5 | consensus_tuned | B sequential (8 per layer) | 2 vs 1 layers | 0.9392 | 0.9276 | 0.0116 | 0.0089 | 0.0155 | 5 | 0.0080 | A better |
| 6 | consensus_tuned | B sequential (8 per layer) | 3 vs 1 layers | 0.9458 | 0.9291 | 0.0167 | 0.0137 | 0.0209 | 5 | 0.0080 | A better |
| 7 | consensus_tuned | B sequential (8 per layer) | 3 vs 2 layers | 0.9459 | 0.9392 | 0.0067 | 0.0057 | 0.0080 | 5 | 0.0080 | A better |
| 8 | consensus_tuned | B sequential (8 per layer) | 4 vs 1 layers | 0.9509 | 0.9291 | 0.0218 | 0.0185 | 0.0254 | 5 | 0.0080 | A better |
| 9 | consensus_tuned | B sequential (8 per layer) | 4 vs 3 layers | 0.9503 | 0.9458 | 0.0045 | 0.0023 | 0.0068 | 5 | 0.0080 | A better |
| 10 | l1 | A repeat (8 features) | 2 vs 1 layers | 0.9300 | 0.9271 | 0.0029 | 0.0021 | 0.0037 | 5 | 0.0080 | A better |
| 11 | l1 | A repeat (8 features) | 3 vs 1 layers | 0.9299 | 0.9271 | 0.0028 | 0.0014 | 0.0042 | 5 | 0.0080 | A better |
| 12 | l1 | A repeat (8 features) | 3 vs 2 layers | 0.9299 | 0.9300 | -0.0001 | -0.0009 | 0.0008 | 3 | 1.0000 | same (within ±0.005) |
| 13 | l1 | A repeat (8 features) | 4 vs 1 layers | 0.9310 | 0.9271 | 0.0039 | 0.0028 | 0.0051 | 5 | 0.0080 | A better |
| 14 | l1 | A repeat (8 features) | 4 vs 3 layers | 0.9310 | 0.9299 | 0.0011 | 0.0005 | 0.0016 | 5 | 0.0080 | A better |
| 15 | l1 | B sequential (8 per layer) | 2 vs 1 layers | 0.9401 | 0.9283 | 0.0119 | 0.0098 | 0.0134 | 5 | 0.0080 | A better |
| 16 | l1 | B sequential (8 per layer) | 3 vs 1 layers | 0.9460 | 0.9274 | 0.0186 | 0.0158 | 0.0216 | 5 | 0.0080 | A better |
| 17 | l1 | B sequential (8 per layer) | 3 vs 2 layers | 0.9469 | 0.9399 | 0.0070 | 0.0057 | 0.0085 | 5 | 0.0080 | A better |
| 18 | l1 | B sequential (8 per layer) | 4 vs 1 layers | 0.9516 | 0.9274 | 0.0242 | 0.0216 | 0.0263 | 5 | 0.0080 | A better |
| 19 | l1 | B sequential (8 per layer) | 4 vs 3 layers | 0.9512 | 0.9456 | 0.0055 | 0.0032 | 0.0080 | 5 | 0.0080 | A better |

**4. Compared with classical models on the same features**

|  | selector | design | layers | features | VQC | lr | lr2 | xgb | same_size_quad |
|---|---|---|---|---|---|---|---|---|---|
| 0 | consensus_tuned | A repeat (8 features) | 1 | 8 | 0.9279 | 0.9271 | 0.9365 | 0.9308 | 0.9296 |
| 1 | consensus_tuned | B sequential (8 per layer) | 1 | 8 | 0.9291 | 0.9271 | 0.9365 | 0.9308 | 0.9296 |
| 2 | consensus_tuned | A repeat (8 features) | 2 | 8 | 0.9321 | 0.9271 | 0.9365 | 0.9308 | 0.9329 |
| 3 | consensus_tuned | B sequential (8 per layer) | 2 | 16 | 0.9392 | 0.9319 | 0.9482 | 0.9578 | 0.9392 |
| 4 | consensus_tuned | A repeat (8 features) | 3 | 8 | 0.9325 | 0.9271 | 0.9365 | 0.9308 | 0.9339 |
| 5 | consensus_tuned | B sequential (8 per layer) | 3 | 24 | 0.9458 | 0.9395 | 0.9549 | 0.9600 | 0.9472 |
| 6 | consensus_tuned | A repeat (8 features) | 4 | 8 | 0.9338 | 0.9271 | 0.9365 | 0.9308 | 0.9345 |
| 7 | consensus_tuned | B sequential (8 per layer) | 4 | 32 | 0.9503 | 0.9416 | 0.9582 | NaN | 0.9505 |
| 8 | l1 | A repeat (8 features) | 1 | 8 | 0.9271 | 0.9265 | 0.9348 | 0.9320 | 0.9289 |
| 9 | l1 | B sequential (8 per layer) | 1 | 8 | 0.9274 | 0.9265 | 0.9348 | 0.9320 | 0.9289 |
| 10 | l1 | A repeat (8 features) | 2 | 8 | 0.9300 | 0.9265 | 0.9348 | 0.9320 | 0.9301 |
| 11 | l1 | B sequential (8 per layer) | 2 | 16 | 0.9399 | 0.9292 | 0.9454 | 0.9495 | 0.9392 |
| 12 | l1 | A repeat (8 features) | 3 | 8 | 0.9299 | 0.9265 | 0.9348 | 0.9320 | 0.9303 |
| 13 | l1 | B sequential (8 per layer) | 3 | 24 | 0.9456 | 0.9403 | 0.9541 | 0.9587 | 0.9483 |
| 14 | l1 | A repeat (8 features) | 4 | 8 | 0.9310 | 0.9265 | 0.9348 | 0.9320 | 0.9315 |
| 15 | l1 | B sequential (8 per layer) | 4 | 32 | 0.9512 | 0.9377 | 0.9587 | 0.9635 | 0.9531 |


### 02_entanglement.ipynb

**2. Does the wiring change accuracy?**

| entangler | all | chain | none | ring |
|---|---|---|---|---|
| selector |  |  |  |  |
| cohen_dedup | NaN | NaN | NaN | 0.9466 |
| consensus | NaN | NaN | NaN | 0.9511 |
| consensus_tuned | 0.9498 | 0.9508 | 0.9465 | 0.9503 |
| l1 | 0.9511 | 0.9514 | 0.9488 | 0.9512 |
| mi | NaN | NaN | NaN | 0.9475 |
| pca | NaN | NaN | NaN | 0.9361 |
| pls | NaN | NaN | NaN | 0.9425 |
| qsep | NaN | NaN | NaN | 0.9442 |
| random | NaN | NaN | NaN | 0.9123 |

**2. Does the wiring change accuracy?**

|  | selector | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | cohen_dedup | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 1 | cohen_dedup | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 2 | cohen_dedup | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 3 | consensus | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 4 | consensus | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 5 | consensus | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 6 | consensus_tuned | none vs ring | 0.9465 | 0.9503 | -0.0038 | -0.0049 | -0.0026 | 0.0 | 0.0108 | B better |
| 7 | consensus_tuned | chain vs ring | 0.9508 | 0.9503 | 0.0005 | -0.0006 | 0.0016 | 2.0 | 1.0000 | same (within ±0.005) |
| 8 | consensus_tuned | all vs ring | 0.9498 | 0.9503 | -0.0005 | -0.0018 | 0.0006 | 3.0 | 1.0000 | same (within ±0.005) |
| 9 | l1 | none vs ring | 0.9488 | 0.9512 | -0.0024 | -0.0034 | -0.0012 | 0.0 | 0.0108 | B better |
| 10 | l1 | chain vs ring | 0.9514 | 0.9512 | 0.0002 | -0.0004 | 0.0008 | 4.0 | 1.0000 | same (within ±0.005) |
| 11 | l1 | all vs ring | 0.9511 | 0.9512 | -0.0001 | -0.0008 | 0.0006 | 2.0 | 1.0000 | same (within ±0.005) |
| 12 | mi | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 13 | mi | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 14 | mi | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 15 | pca | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 16 | pca | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 17 | pca | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 18 | pls | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 19 | pls | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 20 | pls | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 21 | qsep | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 22 | qsep | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 23 | qsep | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 24 | random | none vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 25 | random | chain vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |
| 26 | random | all vs ring | NaN | NaN | NaN | NaN | NaN | NaN | 1.0000 | no clear difference |

**3. How entangled are the trained model's states?**

|  | none | chain | ring | all |
|---|---|---|---|---|
| mean_Q | -0.0 | 0.7409 | 0.9109 | 0.7362 |
| min_Q | -0.0 | 0.5040 | 0.7440 | 0.5121 |
| max_Q | 0.0 | 0.9174 | 0.9938 | 0.9471 |
| mean_pair_MI | 0.0 | 0.0855 | 0.0662 | 0.0882 |
| mean_pair_concurrence | 0.0 | 0.0058 | 0.0027 | 0.0066 |

**4. Do MI and normal ECGs end up with different entanglement?**

```
mean Q  MI: 0.9675   normal: 0.8818   AUC of Q alone: 0.940
```


### 04_poster_selectors.ipynb

**04 · The poster's feature selectors, at angle scale π/6**

| k | 8 | 16 | 32 |
|---|---|---|---|
| selector |  |  |  |
| cohen_dedup | 0.9190 | 0.9344 | 0.9466 |
| consensus | 0.9242 | 0.9379 | 0.9511 |
| consensus_tuned | 0.9279 | 0.9392 | 0.9503 |
| l1 | 0.9271 | 0.9386 | 0.9512 |
| mi | 0.9268 | 0.9401 | 0.9475 |
| pca | 0.9022 | 0.9283 | 0.9361 |
| pls | 0.9421 | 0.9441 | 0.9425 |
| qsep | 0.9174 | 0.9300 | 0.9442 |
| random | 0.7921 | 0.8740 | 0.9123 |

**Each selector against L1 (paired, Holm-corrected within this notebook; exploratory)**

|  | k | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | cohen_dedup vs l1 | 0.9190 | 0.9291 | -0.0101 | -0.0125 | -0.0077 | 0 | 0.0096 | B better |
| 1 | 8 | consensus vs l1 | 0.9242 | 0.9278 | -0.0036 | -0.0075 | 0.0002 | 1 | 0.5024 | no clear difference |
| 2 | 8 | consensus_tuned vs l1 | 0.9279 | 0.9271 | 0.0009 | -0.0022 | 0.0041 | 3 | 1.0000 | same (within ±0.005) |
| 3 | 8 | mi vs l1 | 0.9268 | 0.9273 | -0.0005 | -0.0024 | 0.0015 | 1 | 1.0000 | same (within ±0.005) |
| 4 | 8 | pca vs l1 | 0.9022 | 0.9274 | -0.0252 | -0.0307 | -0.0181 | 0 | 0.0096 | B better |
| 5 | 8 | pls vs l1 | 0.9421 | 0.9278 | 0.0143 | 0.0112 | 0.0174 | 5 | 0.0096 | A better |
| 6 | 8 | qsep vs l1 | 0.9174 | 0.9258 | -0.0084 | -0.0106 | -0.0052 | 0 | 0.0096 | B better |
| 7 | 8 | random vs l1 | 0.7921 | 0.9272 | -0.1351 | -0.1712 | -0.1013 | 0 | 0.0096 | B better |
| 8 | 16 | cohen_dedup vs l1 | 0.9344 | 0.9385 | -0.0041 | -0.0059 | -0.0022 | 0 | 0.0096 | B better |
| 9 | 16 | consensus vs l1 | 0.9379 | 0.9383 | -0.0005 | -0.0024 | 0.0011 | 2 | 1.0000 | same (within ±0.005) |
| 10 | 16 | consensus_tuned vs l1 | 0.9392 | 0.9386 | 0.0006 | -0.0031 | 0.0043 | 3 | 1.0000 | same (within ±0.005) |
| 11 | 16 | mi vs l1 | 0.9401 | 0.9386 | 0.0015 | -0.0020 | 0.0047 | 3 | 1.0000 | same (within ±0.005) |
| 12 | 16 | pca vs l1 | 0.9283 | 0.9385 | -0.0102 | -0.0126 | -0.0075 | 0 | 0.0096 | B better |
| 13 | 16 | pls vs l1 | 0.9441 | 0.9383 | 0.0058 | 0.0045 | 0.0068 | 4 | 0.0096 | A better |
| 14 | 16 | qsep vs l1 | 0.9300 | 0.9388 | -0.0088 | -0.0110 | -0.0063 | 0 | 0.0096 | B better |
| 15 | 16 | random vs l1 | 0.8740 | 0.9385 | -0.0645 | -0.0801 | -0.0498 | 0 | 0.0096 | B better |
| 16 | 32 | cohen_dedup vs l1 | 0.9466 | 0.9512 | -0.0046 | -0.0057 | -0.0035 | 0 | 0.0096 | B better |
| 17 | 32 | consensus vs l1 | 0.9511 | 0.9512 | -0.0000 | -0.0016 | 0.0018 | 2 | 1.0000 | same (within ±0.005) |
| 18 | 32 | consensus_tuned vs l1 | 0.9503 | 0.9512 | -0.0009 | -0.0040 | 0.0017 | 2 | 1.0000 | same (within ±0.005) |
| 19 | 32 | mi vs l1 | 0.9475 | 0.9512 | -0.0037 | -0.0063 | -0.0009 | 1 | 0.1008 | no clear difference |
| 20 | 32 | pca vs l1 | 0.9361 | 0.9512 | -0.0151 | -0.0175 | -0.0131 | 0 | 0.0096 | B better |
| 21 | 32 | pls vs l1 | 0.9425 | 0.9512 | -0.0086 | -0.0112 | -0.0063 | 0 | 0.0096 | B better |
| 22 | 32 | qsep vs l1 | 0.9442 | 0.9512 | -0.0069 | -0.0093 | -0.0046 | 0 | 0.0096 | B better |
| 23 | 32 | random vs l1 | 0.9123 | 0.9512 | -0.0389 | -0.0539 | -0.0224 | 0 | 0.0096 | B better |

**Quantum vs classical on the same selected features**

|  | model | lr | lr2 | pm_quad | vqc | xgb |
|---|---|---|---|---|---|---|
| k | selector |  |  |  |  |  |
| 8 | cohen_dedup | 0.9166 | 0.9250 | 0.9182 | 0.9190 | 0.9279 |
| 8 | consensus | 0.9199 | 0.9272 | 0.9267 | 0.9242 | 0.9348 |
| 8 | consensus_tuned | 0.9227 | 0.9347 | 0.9307 | 0.9279 | 0.9421 |
| 8 | l1 | 0.9222 | 0.9311 | 0.9280 | 0.9271 | 0.9378 |
| 8 | mi | 0.9112 | 0.9345 | 0.9291 | 0.9268 | 0.9438 |
| 8 | pca | 0.9016 | 0.9139 | 0.9008 | 0.9022 | 0.9180 |
| 8 | pls | 0.9477 | 0.9460 | 0.9411 | 0.9421 | 0.9474 |
| 8 | qsep | 0.9159 | 0.9286 | 0.9246 | 0.9174 | 0.9378 |
| 8 | random | 0.7123 | 0.8140 | 0.8052 | 0.7921 | 0.8461 |
| 16 | cohen_dedup | 0.9293 | 0.9395 | 0.9330 | 0.9344 | 0.9436 |
| 16 | consensus | 0.9266 | 0.9492 | 0.9402 | 0.9379 | 0.9500 |
| 16 | consensus_tuned | 0.9317 | 0.9480 | 0.9400 | 0.9392 | 0.9539 |
| 16 | l1 | 0.9320 | 0.9466 | 0.9402 | 0.9386 | 0.9517 |
| 16 | mi | 0.9242 | 0.9490 | 0.9355 | 0.9401 | 0.9573 |
| 16 | pca | 0.9289 | 0.9362 | 0.9298 | 0.9283 | 0.9456 |
| 16 | pls | 0.9480 | 0.9514 | 0.9479 | 0.9441 | 0.9511 |
| 16 | qsep | 0.9215 | 0.9450 | 0.9262 | 0.9300 | 0.9550 |
| 16 | random | 0.8316 | 0.8873 | 0.8632 | 0.8740 | 0.9057 |
| 32 | cohen_dedup | 0.9471 | 0.9549 | 0.9473 | 0.9466 | 0.9624 |
| 32 | consensus | 0.9432 | 0.9613 | 0.9540 | 0.9511 | 0.9645 |
| 32 | consensus_tuned | 0.9424 | 0.9580 | 0.9510 | 0.9503 | 0.9648 |
| 32 | l1 | 0.9452 | 0.9587 | 0.9536 | 0.9512 | 0.9640 |
| 32 | mi | 0.9316 | 0.9533 | 0.9448 | 0.9475 | 0.9621 |
| 32 | pca | 0.9435 | 0.9542 | 0.9450 | 0.9361 | 0.9533 |
| 32 | pls | 0.9502 | 0.9553 | 0.9532 | 0.9425 | 0.9548 |
| 32 | qsep | 0.9352 | 0.9527 | 0.9432 | 0.9442 | 0.9604 |
| 32 | random | 0.8993 | 0.9148 | 0.9121 | 0.9123 | 0.9262 |

**What weights did the tuned hybrid choose?**

|  | fold | l1 | mi | qsep |
|---|---|---|---|---|
| 3 | 0 | 0.00 | 1.00 | 0.00 |
| 2 | 1 | 0.75 | 0.00 | 0.25 |
| 0 | 2 | 0.75 | 0.00 | 0.25 |
| 4 | 3 | 0.75 | 0.25 | 0.00 |
| 1 | 4 | 0.25 | 0.75 | 0.00 |

