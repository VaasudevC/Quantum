"""Combine the five heads into one answer for any ECG: healthy, or a heart attack and the likely wall(s).

Chain:  P(MI)  ->  if it is an MI: P(wall | MI) for each of the four walls  ->  P(wall) = P(MI) x P(wall | MI)

Raw model scores are not probabilities. For each test fold, calibration and yes/no thresholds are learned from the SAME
model's scores on the other folds' unseen patients, so the test fold never influences its own answer.

AUC is computed inside each fold and then averaged. Scores of different folds come from different trained models, so
pooling them into one AUC would punish or favour a family for its scale instead of its ranking.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from pilot import data as D, models as M
from pilot.run import RES, load

CLASSICAL = ("lr", "lr2", "xgb", "rf_all", "xgb_all")
SHOWN = {"anterior": "AMI (front wall)", "inferior": "IMI (bottom wall)", "lateral": "lateral (side wall)", "posterior": "posterior (back wall, exploratory)"}


def _calibrator(s, y):
    m = LogisticRegression(C=1e3).fit(s[:, None], y); f, t, th = roc_curve(y, m.predict_proba(s[:, None])[:, 1])
    return m, float(th[1:][np.argmax((t - f)[1:])])                    # threshold with the best sensitivity + specificity


def _fit_scale(s):
    """Bring any score to a comparable range: log-odds for probabilities, unchanged for margins."""
    s = np.asarray(s, float)
    return np.log(np.clip(s, 1e-4, 1 - 1e-4) / np.clip(1 - s, 1e-4, 1)) if s.min() >= 0 and s.max() <= 1 else s


def predictions(family, folder="localiser", half="pilot"):
    """One row per unseen patient: probabilities and yes/no answers. family = 'quantum', 'classical' or one model name.

    'classical' takes, for every head and fold, the classical model with the best cross-validation score in training.
    """
    R = {(r["task"], r["fold"], r["model"]): r for r in load(folder)}; t = D.table()
    pool = {"quantum": ("vqc_lead",), "classical": CLASSICAL}.get(family, (family,))
    miss = [k for k in ((task, f, m) for task in D.TASKS for f in range(D.N_FOLDS) for m in pool) if k not in R]
    if miss:
        raise FileNotFoundError(f"{len(miss)} runs missing, e.g. {miss[0]}. Run  python -m pilot.run --study localiser")
    out = t.loc[t.half == half, ["ecg_id", "fold", *D.TASKS]].copy(); ix = out.index.to_numpy()
    for task in D.TASKS:
        y = t[task].to_numpy(); p = np.full(len(t), np.nan); yes = np.zeros(len(t), bool); S = {}
        for m in pool:
            S[m] = np.full(len(t), np.nan)
            for f in range(D.N_FOLDS):
                S[m][D.fold_rows(half, f)[1]] = _fit_scale(R[task, f, m]["scores"])
        for f in range(D.N_FOLDS):
            m = max(pool, key=lambda m: R[task, f, m]["cv_auc"]); other, te = D.fold_rows(half, f); other = other[y[other] >= 0]
            c, th = _calibrator(S[m][other], y[other]); p[te] = c.predict_proba(S[m][te][:, None])[:, 1]; yes[te] = p[te] >= th
        out["p_" + task], out["yes_" + task] = p[ix], yes[ix]
    for w in D.WALLS:
        out["any_" + w] = out.p_MI * out["p_" + w]; out["call_" + w] = out.yes_MI & out["yes_" + w]
    return out


def _fold_auc(y, s, fold):
    return float(np.mean([roc_auc_score(y[fold == f], s[fold == f]) for f in np.unique(fold)]))


def _resample(y, fold, rng):
    """Redraw patients inside every fold, keeping its number of yes and no."""
    return np.concatenate([rng.choice(i, len(i)) for f in np.unique(fold) for c in (0, 1) for i in [np.flatnonzero((fold == f) & (y == c))]])


def report(p, B=1000):
    """How good is each answer on unseen patients?
    auc_in_question: MI vs healthy, or this wall vs other heart attacks.  auc_any_ecg: this wall vs everybody, healthy included."""
    rows = []
    for k in D.TASKS:
        q = p[p[k] >= 0]; y, s, f = q[k].to_numpy(), q["p_" + k].to_numpy(), q.fold.to_numpy(); rng = np.random.default_rng(0)
        v = [_fold_auc(y[j], s[j], f[j]) for j in (_resample(y, f, rng) for _ in range(B))]; call = "yes_MI" if k == "MI" else "call_" + k
        a = p[(p.MI == 0) | (p[k] >= 0)]; ya = (a[k] == 1).to_numpy(); c = a[call].to_numpy()
        rows.append(dict(answer="heart attack" if k == "MI" else SHOWN[k], patients=int(ya.sum()), auc_in_question=_fold_auc(y, s, f), lo=np.quantile(v, .025),
                         hi=np.quantile(v, .975), auc_any_ecg=_fold_auc(ya, a["p_MI" if k == "MI" else "any_" + k].to_numpy(), a.fold.to_numpy()),
                         found=c[ya].mean(), false_alarm=c[~ya].mean(), right_when_called=ya[c].mean() if c.any() else np.nan))
    return pd.DataFrame(rows)


def paired_difference(a, b, B=2000):
    """AUC of a minus AUC of b for each question, on the same unseen patients (bootstrap over patients inside folds)."""
    rows = []
    for k in D.TASKS:
        i = (a[k] >= 0).to_numpy(); y, f = a[k].to_numpy()[i], a.fold.to_numpy()[i]; s, r = a["p_" + k].to_numpy()[i], b["p_" + k].to_numpy()[i]
        rng = np.random.default_rng(0); v = [_fold_auc(y[j], s[j], f[j]) - _fold_auc(y[j], r[j], f[j]) for j in (_resample(y, f, rng) for _ in range(B))]
        rows.append(dict(answer=k, difference=_fold_auc(y, s, f) - _fold_auc(y, r, f), lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
    return pd.DataFrame(rows)


def answer(row):
    """Plain-words answer for one patient row from predictions(). "Flagged" = above the threshold, which can be a low chance for a rare wall."""
    walls = {w: row["p_" + w] for w in D.WALLS}
    if not row.yes_MI:
        return f"No heart attack flagged (chance {row.p_MI:.0%})."
    named = [w for w in D.WALLS if row["yes_" + w]] or [max(walls, key=walls.get)]
    return f"Heart attack flagged (chance {row.p_MI:.0%}). Wall flagged: " + ", ".join(f"{SHOWN[w]} {walls[w]:.0%}" for w in named) + "."


class QuantumLocaliser:
    """The final quantum model for new ECGs: five trained circuits, their scalers, calibration and thresholds in one file."""
    FILE = RES / "localiser" / "quantum_localiser.npz"

    @classmethod
    def train(cls, half="pilot"):
        """Train on all patients of a half, with the settings chosen most often during cross-validation."""
        R = [r for r in load("localiser") if r["model"] == "vqc_lead" and r["half"] == half]; X = D.matrix(); rows = np.flatnonzero((D.table().half == half).to_numpy()); out = {}
        for k in D.TASKS:
            hp = [json.dumps(r["hp"], sort_keys=True) for r in R if r["task"] == k]; assert len(hp) == D.N_FOLDS, f"{k}: run the localiser study first"
            hp = json.loads(max(sorted(set(hp)), key=hp.count)); y = D.labels(k); tr = rows[y[rows] >= 0]; sc = D.Scaler(X[tr]); m = M.LeadVQC()
            s = np.full(len(y), np.nan)
            for r in R:
                if r["task"] == k:
                    s[D.fold_rows(half, r["fold"])[1]] = r["scores"]
            c, th = _calibrator(s[tr], y[tr])
            out.update({f"{k}_params": dict(m.train(sc(X[tr]), y[tr], hp["l2"], 0, (hp["steps"],)))[hp["steps"]], f"{k}_scaler": np.stack([sc.med, sc.mu, sc.sd]),
                        f"{k}_cal": np.array([c.coef_[0, 0], c.intercept_[0], th])})
        np.savez(cls.FILE, features=np.array(D.FEATURES), **out)
        return cls()

    def __init__(self, file=None):
        self.z = np.load(file or self.FILE)

    def predict(self, features: dict) -> dict:
        """features: the 32 numbers by name, e.g. {'V1_q_depth': -0.1, ...} (made by phase0 extract_st_features.py)."""
        missing = [f for f in self.z["features"] if f not in features]
        if missing:
            raise KeyError(f"missing features: {missing}")
        x = np.array([[float(features[f]) for f in self.z["features"]]]); m = M.LeadVQC(); row = {}
        for k in D.TASKS:
            sc = D.Scaler.__new__(D.Scaler); sc.med, sc.mu, sc.sd = self.z[k + "_scaler"]; a, b, th = self.z[k + "_cal"]
            p = 1 / (1 + np.exp(-(a * m.decision(sc(x), self.z[k + "_params"])[0] + b))); row["p_" + k], row["yes_" + k] = float(p), bool(p >= th)
        row["answer"] = answer(pd.Series(row)); return row
