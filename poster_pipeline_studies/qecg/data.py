"""Data: PTB-XL ST/T/QRS feature table, MI vs NORM, patient-grouped folds, preprocessing.

Copied from cloud_repo/scale_cv.py and cloud_repo/ieee/data.py (same numerics, same splits), so every result here is
directly comparable with the 5,940-run campaign:

* 14,965 recordings (5,454 MI, 9,511 NORM), 249 numeric features, label = "MI".
* Outer split: StratifiedGroupKFold(5, shuffle=True, random_state=0), grouped by patient_id, so a patient is never in
  both training and test.
* Inside each training fold, 1/8 of the patients are held out for validation (StratifiedGroupKFold(8, random_state=fold)).
  Validation picks the stopping step; the test fold is scored once.
* Preprocessing (median imputation + z-score) is fitted on the inner-training rows only.
* Small-N subsets: one record per patient, label-stratified, seeded, nested (250 is inside 500, and so on).
"""
from __future__ import annotations
import math, os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", ROOT / "data"))
DROP = {"ecg_id", "label_class", "label_subclass", "age", "sex", "patient_id", "strat_fold"}


def _find(name):
    for p in (DATA_DIR / name, DATA_DIR / (name + ".gz")):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}(.gz) not found in {DATA_DIR} (set ECG_DATA_DIR)")


@lru_cache(maxsize=1)
def load():
    """X (14965, 249) with NaN for missing, y (1 = MI), patient ids, feature names."""
    df = pd.read_csv(_find("st_features_plus_TR.csv"))
    meta = pd.read_csv(_find("ptbxl_database.csv"), usecols=["ecg_id", "patient_id", "strat_fold"])
    df = df.merge(meta, on="ecg_id", how="left")
    feats = [c for c in df.columns if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feats].astype(float).to_numpy()
    X[~np.isfinite(X)] = np.nan
    y = (df["label_class"] == "MI").astype(int).to_numpy()
    return X, y, df["patient_id"].to_numpy(), tuple(feats)


@lru_cache(maxsize=8)
def fold_split(fold: int):
    """(inner-train, validation, test) row indices for outer fold 0..4 — identical to scale_cv.splits('grouped5', fold)."""
    X, y, g, _ = load()
    outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    tr_all, te = outer[fold]
    itr, iva = next(StratifiedGroupKFold(8, shuffle=True, random_state=fold).split(X[tr_all], y[tr_all], g[tr_all]))
    return tr_all[itr], tr_all[iva], te


def standardize(X, fit_rows):
    """Median-impute and z-score using statistics of fit_rows only (no information from validation or test)."""
    med = np.nan_to_num(np.nanmedian(X[fit_rows], axis=0))
    Xi = np.where(np.isnan(X), med, X)
    mu, sd = Xi[fit_rows].mean(0), Xi[fit_rows].std(0); sd[sd < 1e-9] = 1
    return (Xi - mu) / sd


def small_n_rows(fold: int, n_train: int, subset_seed: int = 0):
    """Training rows for a small-data run: N patients (one record each), label-stratified, nested in N.
    Same rule as cloud_repo/ieee/data.subset_rows(n_train=N) for the MI-vs-NORM task."""
    X, y, g, _ = load()
    tr, va, _ = fold_split(fold)
    train_all = np.concatenate([tr, va])
    pats = {}
    for r in train_all:
        pats[g[r]] = max(pats.get(g[r], 0), y[r])
    P = np.array(sorted(pats)); L = np.array([pats[p] for p in P])
    rng = np.random.default_rng(10_000 + 100 * fold + subset_seed)
    strata = {c: P[L == c][rng.permutation(int((L == c).sum()))] for c in (0, 1)}
    first = {}
    for r in np.sort(train_all):
        first.setdefault(g[r], r)
    n1 = sum(len(s) for s in strata.values())
    take = {c: max(5, round(n_train * len(s) / n1)) for c, s in strata.items()}
    take[0] = n_train - take[1]
    keep = np.concatenate([[first[p] for p in s[:take[c]]] for c, s in strata.items()])
    keep = np.sort(keep)
    return np.intersect1d(tr, keep), np.intersect1d(va, keep)
