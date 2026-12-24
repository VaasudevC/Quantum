# Poster-pipeline studies: layers, entanglement, selectors, and the small-data result explained

This folder answers four questions from the December meeting with code you can rerun and notebooks you can read:

| Notebook | Question | Needs the server run? |
|---|---|---|
| `notebooks/01_layers.ipynb` | Why 4 layers? Compare 1, 2, 3 and 4 layers | yes |
| `notebooks/02_entanglement.ipynb` | Which qubits are connected, how entangled are the states, do the CNOTs matter? | yes |
| `notebooks/03_small_data_explained.ipynb` | The small-data result and every statistics term on that slide, from the basics | **no** (uses the campaign's results; already run) |
| `notebooks/04_poster_selectors.ipynb` | The poster's selectors at angle scale π/6 | yes |
| `notebooks/05_small_data_followup.ipynb` | Small-data result: shuffled-label control, replication on a fresh patient draw, and whether the CNOTs or the depth cause the gain | yes |

## The pipeline (kept from the poster; one change)

* PTB-XL, MI vs normal, 14,965 ECGs, 249 ST/T/QRS features. Patient-grouped 5-fold cross-validation; 1/8 of each training fold held out
  as validation (picks the stopping step); the test fold is scored once.
* Circuit: 8 qubits; per layer Ry(encoding + trainable offset), trainable Rz, ring of CNOTs; final Ry; linear readout on ⟨Z⟩.
  81 parameters at 4 layers. Features loaded 8 per layer (data re-uploading).
* Selectors: the poster's nine (`l1, mi, qsep, cohen_dedup, consensus, consensus_tuned, pca, pls, random`).
* **The one change: angle = π/6 · tanh(z)** instead of π · tanh(z). At π the model collapses as features are added
  (32 features: AUC 0.797 at π vs 0.951 at π/6, 25 of 25 runs).
* Training as in the campaign: Adam, learning rate 0.01, batches of 1,000, 1,000 steps, class-weighted loss, validation checked
  every 25 steps and the best step kept. (The poster used 300 steps; the campaign showed most learning is done by then.)

**Reconstructed selectors.** The poster's own code for `mi`, `qsep`, `consensus` and `consensus_tuned` is not in the project folder,
only one-line descriptions in the teammate's report. They are rebuilt in `qecg/selectors.py` from those descriptions. Ask the teammate
for the original code before calling them "the poster's".

## Reproducibility

* `qecg/` reuses the campaign's code (`cloud_repo/scale_cv.py`, `cloud_repo/ieee/`) with the same numerics. The circuit file differs only
  in how the CNOT block is built (needed for the entanglement study); for the ring it is identical.
* `python -m tests.test_matches_campaign` trains the poster circuit for 100 steps and checks it gives **exactly** the validation and
  test AUCs logged by the campaign (fold 0, seed 0). Run it first on any new machine.
* Every run is one line in `results/runs/rows_*.jsonl` with its full settings, features used, trained parameters, AUC trace and test
  scores. Runs are identified by their settings, so restarting never repeats or duplicates work.
* Package versions are pinned in `requirements.txt` (same as the campaign).

## Running it (Gauri's server)

```bash
bash run_server.sh          # checks reproduction, 5-minute smoke test, then the full run in the background
tail -f results/run.log     # progress
.venv/bin/python -m qecg.run --list      # done / total per experiment
```

On Windows: `run_windows.bat`. One experiment only: `python -m qecg.run --exp layers` (or `entanglement`, `selectors`).

Size: about 1,600 runs (≈ 650 quantum-circuit trainings). On the campaign server (16 workers) expect roughly 3–5 hours; on a 4-core
laptop, about a day. Copy the `results/runs/` folder back, then open the notebooks (`jupyter lab`) and run all cells.

## Files

```
qecg/data.py          data, patient-grouped folds, preprocessing, small-N subsets (campaign code)
qecg/circuit.py       the statevector simulator; entangler = ring | chain | all | none
qecg/models.py        VQC (loading = sequential | repeat), Adam loop, same-size quadratic, LR / LR2 / XGBoost
qecg/selectors.py     the poster's nine selectors
qecg/entanglement.py  Meyer-Wallach Q, pairwise mutual information and concurrence
qecg/analysis.py      paired comparisons, two-level bootstrap, Holm correction (same as the campaign)
qecg/run.py           runs configs/experiments.json; resumable; parallel
configs/experiments.json   every run, listed: layers (570), entanglement (90), selectors (945),
                           controls (20), smalln_replication (195), smalln_mechanism (465),
                           layers/entanglement extra seeds 3-4 (300 + 60)
results/campaign/     small extracts of the campaign used by notebook 03
data/                 the feature table and PTB-XL metadata (copies of cloud_repo/data)
```

## Splitting the work over several machines

`python -m qecg.run --exp ... --shard I/N` runs only share I (0-based) of N, chosen by unit id, so N machines can run one
experiment list with no overlap. Set `QECG_TAG` (e.g. `s0`) on each machine so result files get distinct names; analysis drops any
duplicate unit automatically. `CLOUD_PROMPT.md` is the main cloud session; `CLOUD_PROMPT_EXTRA_0/1/2.md` are three extra sessions
that split the new experiments (controls, small-data replication and mechanism, seeds 3-4, then the selectors).
