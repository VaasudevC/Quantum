"""Data for the ECG localiser: is it a heart attack, and which wall of the heart?

One row = one patient. Five yes/no questions ("heads"):
    MI          heart attack or healthy                        asked of everyone
    anterior    front wall  (codes AMI, ASMI, ALMI)            asked of heart-attack patients only
    inferior    bottom wall (IMI, ILMI, IPLMI, IPMI)
    lateral     side wall   (LMI, ALMI, ILMI, IPLMI)
    posterior   back wall   (PMI, IPMI, IPLMI)
A patient can have several walls, so the wall heads are separate questions, not one 4-way choice.
Wall definitions are those of cloud_repo/configs/sectors.yaml.

Uncertain labels. PTB-XL gives every code a likelihood. 50 or more counts as yes. A code that is written down with a lower
or unknown likelihood is neither yes nor no, so that patient is left out of THAT head (label -1).

Patients
    * one ECG each: the first heart-attack ECG if there is one, otherwise the first ECG;
    * half the patients are the PILOT half, half are the VAULT (kept for one final test);
    * each half has 5 patient folds, shared by all heads, so the heads can be combined for the same unseen patient;
    * from the training folds we draw separate small groups. Groups of one fold share nobody. The first 50 patients of a
      group are inside its first 100, and so on.
"""
from __future__ import annotations
import ast, os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEADS = ("V1", "V2", "V3", "V4", "V5", "V6", "I", "II")          # order on the qubits: around the chest, then the limb leads
KINDS = ("q_depth", "r_amp", "st_amp_j60", "t_amp")               # one kind per circuit layer
FEATURES = tuple(f"{l}_{k}" for k in KINDS for l in LEADS)        # layer 1 = Q of all leads, layer 2 = R, ...
WALLS = {"anterior": ("AMI", "ASMI", "ALMI"), "inferior": ("IMI", "ILMI", "IPLMI", "IPMI"),
         "lateral": ("LMI", "ALMI", "ILMI", "IPLMI"), "posterior": ("PMI", "IPMI", "IPLMI")}
TASKS = ("MI",) + tuple(WALLS)
SMALL_TASKS = ("MI", "anterior", "inferior", "lateral")           # posterior has too few patients for a small-group study
SIZES = (50, 100, 200, 300)
MAX_N, N_DRAWS, N_FOLDS, ALL = 300, 4, 5, 0                       # n = ALL (0) means every training patient
META = {"ecg_id", "label_class", "label_subclass", "age", "sex", "patient_id", "scp_codes", "half", "fold", *TASKS}


def _find(name):
    for d in filter(None, [os.environ.get("ECG_DATA_DIR"), ROOT / "data", ROOT.parent / "poster_pipeline_studies/data",
                           ROOT.parent / "phase3_poster_pipeline_studies/data"]):
        for p in (Path(d) / name, Path(d) / (name + ".gz")):
            if p.exists():
                return p
    raise FileNotFoundError(f"{name}: put it in {ROOT / 'data'} or set ECG_DATA_DIR")


def wall_label(codes: dict, wall: str) -> int:
    """1 = stated with likelihood >= 50, 0 = not mentioned, -1 = mentioned but uncertain."""
    v = [codes[c] for c in WALLS[wall] if c in codes]
    return 0 if not v else (1 if max(v) >= 50 else -1)


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """One row per patient with the five labels, the half and the fold."""
    df = pd.read_csv(_find("st_features_plus_TR.csv"))
    df = df.merge(pd.read_csv(_find("ptbxl_database.csv"), usecols=["ecg_id", "patient_id"]), on="ecg_id", validate="1:1")
    df = df.merge(pd.read_csv(_find("ptbxl_scp_codes.csv")), on="ecg_id", validate="1:1")
    df["MI"] = (df.label_class == "MI").astype(int)
    df = df.sort_values(["MI", "ecg_id"], ascending=[False, True]).drop_duplicates("patient_id").sort_values("ecg_id").reset_index(drop=True)
    codes = df.scp_codes.map(ast.literal_eval)
    for w in WALLS:
        df[w] = np.where(df.MI == 1, codes.map(lambda c: wall_label(c, w)), -1)
    # halves and folds, balanced over every combination of labels (rarest walls first in the key)
    key = df[["MI", "posterior", "lateral", "anterior", "inferior"]].astype(str).agg("|".join, axis=1)
    rng = np.random.default_rng(20261226); slot = np.empty(len(df), int); start = 0
    for k in sorted(key.unique()):
        r = rng.permutation(np.flatnonzero(key == k)); slot[r] = (start + np.arange(len(r))) % (2 * N_FOLDS); start += len(r)
    df["half"] = np.where(slot % 2 == 0, "pilot", "vault"); df["fold"] = slot // 2
    return df


def labels(task) -> np.ndarray:
    return table()[task].to_numpy()


@lru_cache(maxsize=2)
def matrix(which="lead32") -> np.ndarray:
    """'lead32' = the 32 lead features; 'all249' = every measured feature (extra help for some classical models)."""
    df = table()
    cols = list(FEATURES) if which == "lead32" else [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]
    X = df[cols].to_numpy(float).copy(); X[~np.isfinite(X)] = np.nan
    return X


def fold_rows(half, fold):
    """(training rows, test rows) of one fold, all patients."""
    t = table(); h = (t.half == half).to_numpy(); f = (t.fold == fold).to_numpy()
    return np.flatnonzero(h & ~f), np.flatnonzero(h & f)


def group(task, half, fold, draw, n):
    """(training rows, test rows) for one head. n = ALL gives every training patient with a known label."""
    y = labels(task); tr, te = fold_rows(half, fold); tr, te = tr[y[tr] >= 0], te[y[te] >= 0]
    if n == ALL:
        return tr, te
    if not (0 <= draw < N_DRAWS and 0 < n <= MAX_N):
        raise ValueError(f"draw must be below {N_DRAWS} and n at most {MAX_N}")
    rng = np.random.default_rng([7, fold, TASKS.index(task)])
    pos, neg = rng.permutation(tr[y[tr] == 1]), rng.permutation(tr[y[tr] == 0])
    npos = round(MAX_N * len(pos) / len(tr)); nneg = MAX_N - npos
    pos, neg = pos[draw * npos:(draw + 1) * npos], neg[draw * nneg:(draw + 1) * nneg]
    if len(pos) < npos or len(neg) < nneg:
        raise ValueError(f"{task}: not enough patients for separate groups")
    # spread the positives evenly, so every prefix keeps (almost) the natural share
    order = np.argsort(np.concatenate([(np.arange(npos) + .5) / npos, (np.arange(nneg) + .5) / nneg]), kind="stable")
    return np.concatenate([pos, neg])[order][:n], te


class Scaler:
    """Median fill, z-score, tanh. Learns from the training patients only."""
    def __init__(self, X):
        self.med = np.nan_to_num(np.nanmedian(X, axis=0)); A = self._fill(X); self.mu, self.sd = A.mean(0), A.std(0); self.sd[self.sd < 1e-9] = 1

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def __call__(self, X):
        return np.tanh((self._fill(X) - self.mu) / self.sd)


def shuffled_leads(fold, draw):
    """A lead order in which no two neighbouring qubits hold leads that are neighbours in LEADS."""
    rng = np.random.default_rng([99, fold, draw])
    while True:
        p = rng.permutation(8)
        if np.all(np.abs(np.diff(p)) > 1):
            return p


def reorder(T, perm):
    return T.reshape(len(T), len(KINDS), 8)[:, :, perm].reshape(len(T), -1)
