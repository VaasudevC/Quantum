# Cloud summary: extra worker s0, with executed notebooks

Notebooks executed at 06:40 UTC on 2026-12-25 on the results pushed by all sessions up to commit `0bb86e8` (06:34 UTC).
Executed copies: `notebooks/executed/`.

## Status of all experiments (`python -m qecg.run --list`)

```
layers           570 done /   570
entanglement      90 done /    90
selectors        653 done /   945
smalln_replication   195 done /   195
smalln_mechanism   465 done /   465
controls          20 done /    20
layers_extra_seeds   300 done /   300
entanglement_extra_seeds    60 done /    60
```

`selectors` is the only unfinished experiment. This session's three stages (749 units) all finished.

## Failures

* Failed units: none; no `FAILED_*.log` from any session.
* Notebook error cells: none, in any of the five notebooks.

## Read before using the numbers

1. **Notebook 01 leaves out finished runs.** Its filter keeps only runs labelled `layers` or `entanglement`. 152 of the finished
   layers/entanglement runs carry the label `selectors`, because the two experiments share units and each run is stored under the
   experiment that ran it. Most affected: 1 and 2 layers in design B, and the classical comparison, where some means rest on 1 of 5 folds.
   Its tables are copied below as they are, followed by the same calculations on all the finished runs. The notebook was not changed.
2. **Notebook 04 is based on an unfinished experiment** (see its coverage table). Selectors other than `l1` and `consensus_tuned` can
   be averaged over different folds and seeds, so means in the same row or column are not always like for like.

## Notebook 01: layers

### As executed: 359 VQC runs

Mean test AUC by number of layers:

| selector | design | L=1 | L=2 | L=3 | L=4 |
|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 0.9279 | 0.9321 | 0.9325 | 0.9338 |
| consensus_tuned | B sequential (8 per layer) | 0.9291 | 0.9392 | 0.9458 | 0.9503 |
| l1 | A repeat (8 features) | 0.9271 | 0.9300 | 0.9299 | 0.9310 |
| l1 | B sequential (8 per layer) | 0.9274 | 0.9399 | 0.9456 | 0.9512 |

Paired tests:

| selector | design | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 2 vs 1 layers | 0.9321 | 0.9279 | 0.0042 | 0.0030 | 0.0060 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 3 vs 1 layers | 0.9325 | 0.9279 | 0.0046 | 0.0030 | 0.0063 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 3 vs 2 layers | 0.9325 | 0.9321 | 0.0003 | -0.0006 | 0.0016 | 3 | 1.0000 | same (within ±0.005) |
| consensus_tuned | A repeat (8 features) | 4 vs 1 layers | 0.9338 | 0.9279 | 0.0058 | 0.0038 | 0.0080 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 4 vs 3 layers | 0.9338 | 0.9325 | 0.0013 | 0.0004 | 0.0022 | 5 | 0.0108 | A better |
| consensus_tuned | B sequential (8 per layer) | 2 vs 1 layers | 0.9392 | 0.9276 | 0.0116 | 0.0089 | 0.0155 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 3 vs 1 layers | 0.9458 | 0.9291 | 0.0167 | 0.0137 | 0.0209 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 3 vs 2 layers | 0.9459 | 0.9392 | 0.0067 | 0.0057 | 0.0080 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 4 vs 1 layers | 0.9509 | 0.9291 | 0.0218 | 0.0185 | 0.0254 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 4 vs 3 layers | 0.9503 | 0.9458 | 0.0045 | 0.0023 | 0.0068 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 2 vs 1 layers | 0.9300 | 0.9271 | 0.0029 | 0.0021 | 0.0037 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 3 vs 1 layers | 0.9299 | 0.9271 | 0.0028 | 0.0014 | 0.0042 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 3 vs 2 layers | 0.9299 | 0.9300 | -0.0001 | -0.0009 | 0.0008 | 3 | 1.0000 | same (within ±0.005) |
| l1 | A repeat (8 features) | 4 vs 1 layers | 0.9310 | 0.9271 | 0.0039 | 0.0028 | 0.0051 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 4 vs 3 layers | 0.9310 | 0.9299 | 0.0011 | 0.0005 | 0.0016 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 2 vs 1 layers | 0.9401 | 0.9283 | 0.0119 | 0.0098 | 0.0134 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 3 vs 1 layers | 0.9460 | 0.9274 | 0.0186 | 0.0158 | 0.0216 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 3 vs 2 layers | 0.9469 | 0.9399 | 0.0070 | 0.0057 | 0.0085 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 4 vs 1 layers | 0.9516 | 0.9274 | 0.0242 | 0.0216 | 0.0263 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 4 vs 3 layers | 0.9512 | 0.9456 | 0.0055 | 0.0032 | 0.0080 | 5 | 0.0080 | A better |

Against classical models:

| selector | design | layers | features | VQC | lr | lr2 | xgb | same_size_quad |
|---|---|---|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 1 | 8 | 0.9279 | 0.9271 | 0.9365 | 0.9308 | 0.9296 |
| consensus_tuned | B sequential (8 per layer) | 1 | 8 | 0.9291 | 0.9271 | 0.9365 | 0.9308 | 0.9296 |
| consensus_tuned | A repeat (8 features) | 2 | 8 | 0.9321 | 0.9271 | 0.9365 | 0.9308 | 0.9329 |
| consensus_tuned | B sequential (8 per layer) | 2 | 16 | 0.9392 | 0.9319 | 0.9482 | 0.9578 | 0.9392 |
| consensus_tuned | A repeat (8 features) | 3 | 8 | 0.9325 | 0.9271 | 0.9365 | 0.9308 | 0.9339 |
| consensus_tuned | B sequential (8 per layer) | 3 | 24 | 0.9458 | 0.9395 | 0.9549 | 0.9600 | 0.9472 |
| consensus_tuned | A repeat (8 features) | 4 | 8 | 0.9338 | 0.9271 | 0.9365 | 0.9308 | 0.9345 |
| consensus_tuned | B sequential (8 per layer) | 4 | 32 | 0.9503 | 0.9416 | 0.9582 | NaN | 0.9505 |
| l1 | A repeat (8 features) | 1 | 8 | 0.9271 | 0.9265 | 0.9348 | 0.9320 | 0.9289 |
| l1 | B sequential (8 per layer) | 1 | 8 | 0.9274 | 0.9265 | 0.9348 | 0.9320 | 0.9289 |
| l1 | A repeat (8 features) | 2 | 8 | 0.9300 | 0.9265 | 0.9348 | 0.9320 | 0.9301 |
| l1 | B sequential (8 per layer) | 2 | 16 | 0.9399 | 0.9292 | 0.9454 | 0.9495 | 0.9392 |
| l1 | A repeat (8 features) | 3 | 8 | 0.9299 | 0.9265 | 0.9348 | 0.9320 | 0.9303 |
| l1 | B sequential (8 per layer) | 3 | 24 | 0.9456 | 0.9403 | 0.9541 | 0.9587 | 0.9483 |
| l1 | A repeat (8 features) | 4 | 8 | 0.9310 | 0.9265 | 0.9348 | 0.9320 | 0.9315 |
| l1 | B sequential (8 per layer) | 4 | 32 | 0.9512 | 0.9377 | 0.9587 | 0.9635 | 0.9531 |

### Same calculations on all finished runs: 400 VQC runs (not in the notebook)

Mean test AUC by number of layers:

| selector | design | L=1 | L=2 | L=3 | L=4 |
|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 0.9279 | 0.9321 | 0.9325 | 0.9338 |
| consensus_tuned | B sequential (8 per layer) | 0.9279 | 0.9392 | 0.9458 | 0.9503 |
| l1 | A repeat (8 features) | 0.9271 | 0.9300 | 0.9299 | 0.9310 |
| l1 | B sequential (8 per layer) | 0.9271 | 0.9386 | 0.9456 | 0.9512 |

Paired tests:

| selector | design | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 2 vs 1 layers | 0.9321 | 0.9279 | 0.0042 | 0.0030 | 0.0060 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 3 vs 1 layers | 0.9325 | 0.9279 | 0.0046 | 0.0030 | 0.0063 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 3 vs 2 layers | 0.9325 | 0.9321 | 0.0003 | -0.0006 | 0.0016 | 3 | 1.0000 | same (within ±0.005) |
| consensus_tuned | A repeat (8 features) | 4 vs 1 layers | 0.9338 | 0.9279 | 0.0058 | 0.0038 | 0.0080 | 5 | 0.0080 | A better |
| consensus_tuned | A repeat (8 features) | 4 vs 3 layers | 0.9338 | 0.9325 | 0.0013 | 0.0004 | 0.0022 | 5 | 0.0108 | A better |
| consensus_tuned | B sequential (8 per layer) | 2 vs 1 layers | 0.9392 | 0.9279 | 0.0113 | 0.0077 | 0.0157 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 3 vs 1 layers | 0.9458 | 0.9279 | 0.0178 | 0.0140 | 0.0223 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 3 vs 2 layers | 0.9458 | 0.9392 | 0.0066 | 0.0055 | 0.0078 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 4 vs 1 layers | 0.9503 | 0.9279 | 0.0224 | 0.0190 | 0.0253 | 5 | 0.0080 | A better |
| consensus_tuned | B sequential (8 per layer) | 4 vs 3 layers | 0.9503 | 0.9458 | 0.0045 | 0.0023 | 0.0068 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 2 vs 1 layers | 0.9300 | 0.9271 | 0.0029 | 0.0021 | 0.0037 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 3 vs 1 layers | 0.9299 | 0.9271 | 0.0028 | 0.0014 | 0.0042 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 3 vs 2 layers | 0.9299 | 0.9300 | -0.0001 | -0.0009 | 0.0008 | 3 | 1.0000 | same (within ±0.005) |
| l1 | A repeat (8 features) | 4 vs 1 layers | 0.9310 | 0.9271 | 0.0039 | 0.0028 | 0.0051 | 5 | 0.0080 | A better |
| l1 | A repeat (8 features) | 4 vs 3 layers | 0.9310 | 0.9299 | 0.0011 | 0.0005 | 0.0016 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 2 vs 1 layers | 0.9386 | 0.9271 | 0.0115 | 0.0094 | 0.0134 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 3 vs 1 layers | 0.9456 | 0.9271 | 0.0186 | 0.0158 | 0.0217 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 3 vs 2 layers | 0.9456 | 0.9386 | 0.0070 | 0.0055 | 0.0087 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 4 vs 1 layers | 0.9512 | 0.9271 | 0.0241 | 0.0214 | 0.0261 | 5 | 0.0080 | A better |
| l1 | B sequential (8 per layer) | 4 vs 3 layers | 0.9512 | 0.9456 | 0.0055 | 0.0032 | 0.0080 | 5 | 0.0080 | A better |

Against classical models:

| selector | design | layers | features | VQC | lr | lr2 | xgb | same_size_quad |
|---|---|---|---|---|---|---|---|---|
| consensus_tuned | A repeat (8 features) | 1 | 8 | 0.9279 | 0.9227 | 0.9347 | 0.9421 | 0.9307 |
| consensus_tuned | B sequential (8 per layer) | 1 | 8 | 0.9279 | 0.9227 | 0.9347 | 0.9421 | 0.9307 |
| consensus_tuned | A repeat (8 features) | 2 | 8 | 0.9321 | 0.9227 | 0.9347 | 0.9421 | 0.9329 |
| consensus_tuned | B sequential (8 per layer) | 2 | 16 | 0.9392 | 0.9317 | 0.9480 | 0.9539 | 0.9400 |
| consensus_tuned | A repeat (8 features) | 3 | 8 | 0.9325 | 0.9227 | 0.9347 | 0.9421 | 0.9339 |
| consensus_tuned | B sequential (8 per layer) | 3 | 24 | 0.9458 | 0.9395 | 0.9549 | 0.9600 | 0.9472 |
| consensus_tuned | A repeat (8 features) | 4 | 8 | 0.9338 | 0.9227 | 0.9347 | 0.9421 | 0.9345 |
| consensus_tuned | B sequential (8 per layer) | 4 | 32 | 0.9503 | 0.9424 | 0.9580 | 0.9648 | 0.9510 |
| l1 | A repeat (8 features) | 1 | 8 | 0.9271 | 0.9222 | 0.9311 | 0.9378 | 0.9280 |
| l1 | B sequential (8 per layer) | 1 | 8 | 0.9271 | 0.9222 | 0.9311 | 0.9378 | 0.9280 |
| l1 | A repeat (8 features) | 2 | 8 | 0.9300 | 0.9222 | 0.9311 | 0.9378 | 0.9301 |
| l1 | B sequential (8 per layer) | 2 | 16 | 0.9386 | 0.9320 | 0.9466 | 0.9517 | 0.9402 |
| l1 | A repeat (8 features) | 3 | 8 | 0.9299 | 0.9222 | 0.9311 | 0.9378 | 0.9303 |
| l1 | B sequential (8 per layer) | 3 | 24 | 0.9456 | 0.9403 | 0.9541 | 0.9587 | 0.9483 |
| l1 | A repeat (8 features) | 4 | 8 | 0.9310 | 0.9222 | 0.9311 | 0.9378 | 0.9315 |
| l1 | B sequential (8 per layer) | 4 | 32 | 0.9512 | 0.9452 | 0.9587 | 0.9640 | 0.9536 |

## Notebook 02: entanglement

Mean test AUC (only `l1` and `consensus_tuned` were planned for all four wirings):

| entangler selector | all | chain | none | ring |
|---|---|---|---|---|
| cohen_dedup | NaN | NaN | NaN | 0.9466 |
| consensus | NaN | NaN | NaN | 0.9511 |
| consensus_tuned | 0.9498 | 0.9508 | 0.9465 | 0.9503 |
| l1 | 0.9511 | 0.9514 | 0.9488 | 0.9512 |
| mi | NaN | NaN | NaN | 0.9475 |
| pca | NaN | NaN | NaN | 0.9361 |
| pls | NaN | NaN | NaN | 0.9425 |
| qsep | NaN | NaN | NaN | 0.9442 |
| random | NaN | NaN | NaN | 0.9123 |

Paired tests (rows with no planned runs left out):

| selector | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| consensus_tuned | none vs ring | 0.9465 | 0.9503 | -0.0038 | -0.0049 | -0.0026 | 0.0 | 0.0108 | B better |
| consensus_tuned | chain vs ring | 0.9508 | 0.9503 | 0.0005 | -0.0006 | 0.0016 | 2.0 | 1.0000 | same (within ±0.005) |
| consensus_tuned | all vs ring | 0.9498 | 0.9503 | -0.0005 | -0.0018 | 0.0006 | 3.0 | 1.0000 | same (within ±0.005) |
| l1 | none vs ring | 0.9488 | 0.9512 | -0.0024 | -0.0034 | -0.0012 | 0.0 | 0.0108 | B better |
| l1 | chain vs ring | 0.9514 | 0.9512 | 0.0002 | -0.0004 | 0.0008 | 4.0 | 1.0000 | same (within ±0.005) |
| l1 | all vs ring | 0.9511 | 0.9512 | -0.0001 | -0.0008 | 0.0006 | 2.0 | 1.0000 | same (within ±0.005) |

Entanglement of the trained states (fold 0, seed 0, `l1`):

|  | none | chain | ring | all |
|---|---|---|---|---|
| mean_Q | -0.0 | 0.7409 | 0.9109 | 0.7362 |
| min_Q | -0.0 | 0.5040 | 0.7440 | 0.5121 |
| max_Q | 0.0 | 0.9174 | 0.9938 | 0.9471 |
| mean_pair_MI | 0.0 | 0.0855 | 0.0662 | 0.0882 |
| mean_pair_concurrence | 0.0 | 0.0058 | 0.0027 | 0.0066 |

`mean Q  MI: 0.9675   normal: 0.8818   AUC of Q alone: 0.940`

## Notebook 03: small-data result from the campaign

VQC against the same-size quadratic model:

| n_train | vqc | same_size | mean_diff | runs_vqc_ahead | runs |
|---|---|---|---|---|---|
| 250 | 0.9055 | 0.8975 | 0.0081 | 19 | 25 |
| 500 | 0.9223 | 0.9053 | 0.0169 | 24 | 25 |
| 1000 | 0.9396 | 0.9316 | 0.0080 | 24 | 25 |
| 2000 | 0.9472 | 0.9451 | 0.0021 | 18 | 25 |

| N | mean_diff | folds_vqc_ahead | naive_p | two_level_ci | two_level_p | fold_t_ci |
|---|---|---|---|---|---|---|
| 250 | 0.0081 | 4 | 0.0004 | [+0.0008, +0.0151] | 0.0150 | [-0.0013, +0.0175] |
| 500 | 0.0169 | 5 | 0.0002 | [+0.0087, +0.0261] | 0.0002 | [+0.0070, +0.0269] |
| 1000 | 0.0080 | 5 | 0.0002 | [+0.0041, +0.0123] | 0.0002 | [+0.0028, +0.0132] |
| 2000 | 0.0021 | 5 | 0.0006 | [+0.0002, +0.0043] | 0.0180 | [-0.0007, +0.0049] |

The 18 pre-registered tests, with Holm correction:

| id | comparison | N | diff | p_one_sided | p_holm_by_hand | p_holm_official | passes |
|---|---|---|---|---|---|---|---|
| E1-b | VQC (81) vs same-size MLP (<=81) | full | 0.0015 | 0.0002 | 0.0036 | 0.0036 | YES |
| E2-b2 | VQC 6 qubits (85) vs same-size MLP | full | 0.0030 | 0.0002 | 0.0036 | 0.0036 | YES |
| E3-b | VQC vs same-size quadratic | 500 | 0.0169 | 0.0002 | 0.0036 | 0.0036 | YES |
| E3-c | VQC vs same-size quadratic | 1000 | 0.0080 | 0.0002 | 0.0036 | 0.0036 | YES |
| E2-a2 | VQC 4 qubits (73) vs same-size MLP | full | 0.0009 | 0.0142 | 0.1988 | 0.1988 | no |
| E3-a | VQC vs same-size quadratic | 250 | 0.0081 | 0.0150 | 0.1988 | 0.1988 | no |
| E3-d | VQC vs same-size quadratic | 2000 | 0.0021 | 0.0180 | 0.2160 | 0.2160 | no |
| E3-g | VQC vs best classical (inner CV) | 1000 | -0.0008 | 0.6780 | 1.0000 | 1.0000 | no |
| E3-f | VQC vs best classical (inner CV) | 500 | -0.0055 | 0.8468 | 1.0000 | 1.0000 | no |
| E2-b1 | VQC 6 qubits (85) vs same-size quadratic | full | -0.0010 | 0.9422 | 1.0000 | 1.0000 | no |
| E3-e | VQC vs best classical (inner CV) | 250 | -0.0103 | 0.9998 | 1.0000 | 1.0000 | no |
| E1-a | VQC (81) vs same-size quadratic (<=81) | full | -0.0024 | 0.9998 | 1.0000 | 1.0000 | no |
| E2-a1 | VQC 4 qubits (73) vs same-size quadratic | full | -0.0031 | 1.0000 | 1.0000 | 1.0000 | no |
| E3-h | VQC vs best classical (inner CV) | 2000 | -0.0060 | 1.0000 | 1.0000 | 1.0000 | no |
| E4-a | VQC vs same-size quadratic at 100 steps | full | -0.0158 | 1.0000 | 1.0000 | 1.0000 | no |
| E4-b | VQC vs Adam logistic regression at 100 steps | full | -0.0112 | 1.0000 | 1.0000 | 1.0000 | no |
| E4-c | VQC vs same-size quadratic at 200 steps | full | -0.0110 | 1.0000 | 1.0000 | 1.0000 | no |
| E4-d | VQC vs Adam logistic regression at 200 steps | full | -0.0054 | 1.0000 | 1.0000 | 1.0000 | no |

Mean test AUC by training size:

| n_train model | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|
| lr | 0.913 | 0.920 | 0.934 | 0.941 |
| lr2 | 0.876 | 0.914 | 0.937 | 0.950 |
| pm_quad | 0.897 | 0.905 | 0.932 | 0.945 |
| rf | 0.924 | 0.938 | 0.948 | 0.953 |
| svm_rbf | 0.913 | 0.925 | 0.942 | 0.952 |
| vqc | 0.906 | 0.922 | 0.940 | 0.947 |
| xgb | 0.917 | 0.932 | 0.945 | 0.955 |

## Notebook 04: selectors

Units finished / planned (k = number of features):

|  | vqc k=8 | vqc k=16 | vqc k=32 | lr k=8 | lr k=16 | lr k=32 | lr2 k=8 | lr2 k=16 | lr2 k=32 | xgb k=8 | xgb k=16 | xgb k=32 | pm_quad k=8 | pm_quad k=16 | pm_quad k=32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohen_dedup | 10/15 | 10/15 | 15/15 | 4/5 | 4/5 | 2/5 | 3/5 | 5/5 | 4/5 | 3/5 | 3/5 | 3/5 | 11/15 | 10/15 | 9/15 |
| consensus | 11/15 | 14/15 | 15/15 | 5/5 | 3/5 | 4/5 | 3/5 | 2/5 | 4/5 | 2/5 | 4/5 | 3/5 | 13/15 | 11/15 | 7/15 |
| consensus_tuned | 15/15 | 15/15 | 15/15 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 15/15 | 15/15 | 15/15 |
| l1 | 15/15 | 15/15 | 15/15 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 15/15 | 15/15 | 15/15 |
| mi | 9/15 | 15/15 | 15/15 | 1/5 | 2/5 | 5/5 | 4/5 | 4/5 | 3/5 | 4/5 | 3/5 | 4/5 | 10/15 | 6/15 | 10/15 |
| pca | 10/15 | 10/15 | 15/15 | 4/5 | 5/5 | 3/5 | 4/5 | 1/5 | 3/5 | 1/5 | 5/5 | 3/5 | 8/15 | 9/15 | 9/15 |
| pls | 11/15 | 9/15 | 15/15 | 3/5 | 5/5 | 3/5 | 3/5 | 3/5 | 4/5 | 3/5 | 3/5 | 4/5 | 10/15 | 8/15 | 9/15 |
| qsep | 10/15 | 13/15 | 15/15 | 3/5 | 5/5 | 3/5 | 1/5 | 3/5 | 3/5 | 3/5 | 3/5 | 5/5 | 11/15 | 10/15 | 12/15 |
| random | 5/15 | 13/15 | 15/15 | 2/5 | 2/5 | 4/5 | 2/5 | 3/5 | 1/5 | 1/5 | 3/5 | 2/5 | 7/15 | 8/15 | 10/15 |

VQC mean test AUC by number of features:

| k selector | 8 | 16 | 32 |
|---|---|---|---|
| cohen_dedup | 0.9190 | 0.9344 | 0.9466 |
| consensus | 0.9242 | 0.9379 | 0.9511 |
| consensus_tuned | 0.9279 | 0.9392 | 0.9503 |
| l1 | 0.9271 | 0.9386 | 0.9512 |
| mi | 0.9268 | 0.9401 | 0.9475 |
| pca | 0.9022 | 0.9283 | 0.9361 |
| pls | 0.9421 | 0.9441 | 0.9425 |
| qsep | 0.9174 | 0.9300 | 0.9442 |
| random | 0.7921 | 0.8740 | 0.9123 |

Each selector against `l1` (paired):

| k | comparison | mean_a | mean_b | diff | ci_lo | ci_hi | folds_a_ahead | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 8 | cohen_dedup vs l1 | 0.9190 | 0.9291 | -0.0101 | -0.0125 | -0.0077 | 0 | 0.0096 | B better |
| 8 | consensus vs l1 | 0.9242 | 0.9278 | -0.0036 | -0.0075 | 0.0002 | 1 | 0.5024 | no clear difference |
| 8 | consensus_tuned vs l1 | 0.9279 | 0.9271 | 0.0009 | -0.0022 | 0.0041 | 3 | 1.0000 | same (within ±0.005) |
| 8 | mi vs l1 | 0.9268 | 0.9273 | -0.0005 | -0.0024 | 0.0015 | 1 | 1.0000 | same (within ±0.005) |
| 8 | pca vs l1 | 0.9022 | 0.9274 | -0.0252 | -0.0307 | -0.0181 | 0 | 0.0096 | B better |
| 8 | pls vs l1 | 0.9421 | 0.9278 | 0.0143 | 0.0112 | 0.0174 | 5 | 0.0096 | A better |
| 8 | qsep vs l1 | 0.9174 | 0.9258 | -0.0084 | -0.0106 | -0.0052 | 0 | 0.0096 | B better |
| 8 | random vs l1 | 0.7921 | 0.9272 | -0.1351 | -0.1712 | -0.1013 | 0 | 0.0096 | B better |
| 16 | cohen_dedup vs l1 | 0.9344 | 0.9385 | -0.0041 | -0.0059 | -0.0022 | 0 | 0.0096 | B better |
| 16 | consensus vs l1 | 0.9379 | 0.9383 | -0.0005 | -0.0024 | 0.0011 | 2 | 1.0000 | same (within ±0.005) |
| 16 | consensus_tuned vs l1 | 0.9392 | 0.9386 | 0.0006 | -0.0031 | 0.0043 | 3 | 1.0000 | same (within ±0.005) |
| 16 | mi vs l1 | 0.9401 | 0.9386 | 0.0015 | -0.0020 | 0.0047 | 3 | 1.0000 | same (within ±0.005) |
| 16 | pca vs l1 | 0.9283 | 0.9385 | -0.0102 | -0.0126 | -0.0075 | 0 | 0.0096 | B better |
| 16 | pls vs l1 | 0.9441 | 0.9383 | 0.0058 | 0.0045 | 0.0068 | 4 | 0.0096 | A better |
| 16 | qsep vs l1 | 0.9300 | 0.9388 | -0.0088 | -0.0110 | -0.0063 | 0 | 0.0096 | B better |
| 16 | random vs l1 | 0.8740 | 0.9385 | -0.0645 | -0.0801 | -0.0498 | 0 | 0.0096 | B better |
| 32 | cohen_dedup vs l1 | 0.9466 | 0.9512 | -0.0046 | -0.0057 | -0.0035 | 0 | 0.0096 | B better |
| 32 | consensus vs l1 | 0.9511 | 0.9512 | -0.0000 | -0.0016 | 0.0018 | 2 | 1.0000 | same (within ±0.005) |
| 32 | consensus_tuned vs l1 | 0.9503 | 0.9512 | -0.0009 | -0.0040 | 0.0017 | 2 | 1.0000 | same (within ±0.005) |
| 32 | mi vs l1 | 0.9475 | 0.9512 | -0.0037 | -0.0063 | -0.0009 | 1 | 0.1008 | no clear difference |
| 32 | pca vs l1 | 0.9361 | 0.9512 | -0.0151 | -0.0175 | -0.0131 | 0 | 0.0096 | B better |
| 32 | pls vs l1 | 0.9425 | 0.9512 | -0.0086 | -0.0112 | -0.0063 | 0 | 0.0096 | B better |
| 32 | qsep vs l1 | 0.9442 | 0.9512 | -0.0069 | -0.0093 | -0.0046 | 0 | 0.0096 | B better |
| 32 | random vs l1 | 0.9123 | 0.9512 | -0.0389 | -0.0539 | -0.0224 | 0 | 0.0096 | B better |

Quantum and classical models on the same features:

| k | model selector | lr | lr2 | pm_quad | vqc | xgb |
|---|---|---|---|---|---|---|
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

Weights chosen by the tuned hybrid:

| fold | l1 | mi | qsep |
|---|---|---|---|
| 0 | 0.00 | 1.00 | 0.00 |
| 1 | 0.75 | 0.00 | 0.25 |
| 2 | 0.75 | 0.00 | 0.25 |
| 3 | 0.75 | 0.25 | 0.00 |
| 4 | 0.25 | 0.75 | 0.00 |

## Notebook 05: small-data follow-up

Shuffled-label control (test AUC):

| model | count | mean | min | max |
|---|---|---|---|---|
| lr | 5 | 0.496 | 0.413 | 0.554 |
| pm_quad | 5 | 0.491 | 0.368 | 0.614 |
| vqc | 5 | 0.525 | 0.342 | 0.699 |
| xgb | 5 | 0.514 | 0.432 | 0.593 |

Largest distance from 0.5: 0.199

Replication on a fresh patient draw. A = 8-qubit circuit (81 params), B = same-size quadratic (81 params); diff = A - B in test AUC

| N | campaign draw (subset 0) n | campaign draw (subset 0) mean_a | campaign draw (subset 0) mean_b | campaign draw (subset 0) diff | campaign draw (subset 0) ci_lo | campaign draw (subset 0) ci_hi | campaign draw (subset 0) p_one_sided | campaign draw (subset 0) p_holm | campaign draw (subset 0) folds_a_ahead | fresh draw (subset 1) n | fresh draw (subset 1) mean_a | fresh draw (subset 1) mean_b | fresh draw (subset 1) diff | fresh draw (subset 1) ci_lo | fresh draw (subset 1) ci_hi | fresh draw (subset 1) p_one_sided | fresh draw (subset 1) p_holm | fresh draw (subset 1) folds_a_ahead |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 25 | 0.9055 | 0.8975 | 0.0081 | 0.0008 | 0.0151 | 0.0150 | 0.0150 | 4 | 25 | 0.9192 | 0.8934 | 0.0259 | 0.0132 | 0.0407 | 0.0002 | 0.0006 | 5 |
| 500 | 25 | 0.9223 | 0.9053 | 0.0169 | 0.0087 | 0.0261 | 0.0002 | 0.0006 | 5 | 25 | 0.9247 | 0.9158 | 0.0089 | -0.0014 | 0.0186 | 0.0458 | 0.0916 | 4 |
| 1000 | 25 | 0.9396 | 0.9316 | 0.0080 | 0.0041 | 0.0123 | 0.0002 | 0.0006 | 5 | 25 | 0.9415 | 0.9381 | 0.0034 | -0.0006 | 0.0081 | 0.0532 | 0.0916 | 3 |

Mean test AUC on the fresh draw:

| n_train model | 250.0 | 500.0 | 1000.0 |
|---|---|---|---|
| lr | 0.9184 | 0.9300 | 0.9388 |
| lr2 | 0.8961 | 0.9232 | 0.9390 |
| pm_quad | 0.8934 | 0.9158 | 0.9381 |
| vqc | 0.9192 | 0.9247 | 0.9415 |
| xgb | 0.9202 | 0.9357 | 0.9484 |

Mechanism (exploratory):

| comparison | N | n | mean_a | mean_b | diff | ci_lo | ci_hi | p_two_sided | folds_a_ahead |
|---|---|---|---|---|---|---|---|---|---|
| ring (CNOTs) - none | 250 | 25 | 0.9055 | 0.8940 | 0.0115 | 0.0001 | 0.0243 | 0.0480 | 4 |
| ring (CNOTs) - none | 500 | 25 | 0.9223 | 0.9194 | 0.0029 | -0.0052 | 0.0095 | 0.3656 | 3 |
| ring (CNOTs) - none | 1000 | 25 | 0.9396 | 0.9338 | 0.0058 | 0.0018 | 0.0113 | 0.0020 | 5 |
| VQC L=1 - quad (both 33 params) | 250 | 25 | 0.8974 | 0.8929 | 0.0046 | -0.0030 | 0.0121 | 0.2408 | 4 |
| VQC L=1 - quad (both 33 params) | 500 | 25 | 0.9094 | 0.9048 | 0.0046 | -0.0021 | 0.0107 | 0.1788 | 4 |
| VQC L=1 - quad (both 33 params) | 1000 | 25 | 0.9170 | 0.9142 | 0.0028 | -0.0016 | 0.0073 | 0.2128 | 4 |
| VQC L=2 - quad (both 49 params) | 250 | 25 | 0.9037 | 0.8937 | 0.0101 | -0.0026 | 0.0240 | 0.1416 | 3 |
| VQC L=2 - quad (both 49 params) | 500 | 25 | 0.9158 | 0.9107 | 0.0050 | -0.0004 | 0.0102 | 0.0672 | 4 |
| VQC L=2 - quad (both 49 params) | 1000 | 25 | 0.9291 | 0.9227 | 0.0064 | 0.0026 | 0.0100 | 0.0004 | 5 |
| VQC L=4 - quad (both 81 params) [campaign] | 250 | 25 | 0.9055 | 0.8975 | 0.0081 | 0.0008 | 0.0151 | 0.0300 | 4 |
| VQC L=4 - quad (both 81 params) [campaign] | 500 | 25 | 0.9223 | 0.9053 | 0.0169 | 0.0087 | 0.0261 | 0.0004 | 5 |
| VQC L=4 - quad (both 81 params) [campaign] | 1000 | 25 | 0.9396 | 0.9316 | 0.0080 | 0.0041 | 0.0123 | 0.0004 | 5 |
