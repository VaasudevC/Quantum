# Phase 4: ECG localiser and limited-data test

**Goal:** give it any ECG, and it answers healthy, or heart attack and the wall (AMI, IMI, lateral, posterior). Then test whether a quantum model does this better than classical ones when patients are few. The rules are in `PLAN.md`.

| Notebook | What it does |
|---|---|
| `01_data_and_labels` | the five questions, the 32 inputs, how patients are split |
| `02_lead_circuit` | the circuit with one qubit per lead, its two controls |
| `03_localiser` | the any-ECG model: quantum against classical |
| `04_run_small_data` | runs the few-patients study |
| `05_small_data_results` | curves, the tests, patients needed, GO or NO GO |

## Setup
Run from this folder:
```
pip install -r requirements.txt
python -m tests.test_pilot                          # must end with ALL OK
python -m pilot.run --quick                         # 1 to 2 minutes
python -m pilot.run --study localiser --workers 4
python -m pilot.run --study small --workers 4
```
Both studies can be stopped and restarted. Add `--list` to see progress. To use two machines, add `--shard 0/2` and `--shard 1/2`, then put all `rows_*.jsonl` files in the same results folder.

The feature table is found in the neighbouring poster-studies folder, in `data/` here, or in the folder named by `ECG_DATA_DIR`. `numba` makes the circuit about 4 times faster. If it cannot be installed, the code still runs with the same numbers.

## Files
`pilot/data.py` labels and patient groups · `pilot/circuit.py` simulator · `pilot/fast.py` compiled version · `pilot/models.py` all models · `pilot/run.py` runner · `pilot/localiser.py` combines the heads · `pilot/analysis.py` tables · `tests/` checks

A raw ECG file must first be turned into features with `extract_st_features.py` from phase 0. Use its 0.5 to 40 Hz filter: the stored table was made with it (see BRICKWALL.md).
