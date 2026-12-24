"""Loading results and the paired statistics used in every notebook (same method as the campaign, cloud_repo/ieee/analyze.py).

* pair(a, b): match two models run by run (same fold, same seed) and take d = AUC_a - AUC_b.
* two_level_boot: re-draw folds, then the seeds inside each fold (5 seeds of one fold share patients, so they are not independent).
* summarize: mean difference, 95 % bootstrap interval, one-sided p (share of re-draws with d <= 0), fold t-interval, folds ahead.
* holm: Holm correction when several comparisons are tested together.
"""
from __future__ import annotations
import base64, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


EXP_ALIAS = {"layers_extra_seeds": "layers", "entanglement_extra_seeds": "entanglement"}   # seeds 3-4 of the same studies


def load_rows(results="runs", keep_scores=False, full_data_only=True):
    """One row per finished unit (duplicates from several machines dropped).
    full_data_only=True (used by notebooks 01, 02, 04) drops the small-data and shuffled-label runs of notebook 05."""
    d = ROOT / "results" / results
    rows, seen = [], set()
    for p in sorted(d.glob("rows_*.jsonl")):
        for line in p.read_bytes().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["unit_id"] in seen:
                continue
            seen.add(r["unit_id"]); u = r["unit"]
            if full_data_only and (u.get("n_train") or u.get("shuffle_labels")):
                continue
            rec = {**{k: u.get(k) for k in ("exp", "model", "selector", "k", "L", "loading", "entangler", "fold", "seed", "budget", "steps", "n_train")},
                   "subset_seed": u.get("subset_seed", 0), "shuffled": bool(u.get("shuffle_labels")),
                   "unit_id": r["unit_id"], "test_auc": r["test_auc"], "val_auc": r.get("val_auc"), "cv_auc": r.get("cv_auc"),
                   "best_step": r.get("best_step"), "n_params": r.get("n_params"), "trace": r.get("trace"), "params": r.get("params"),
                   "features": r.get("features"), "selector_info": r.get("selector_info")}
            rec["exp"] = EXP_ALIAS.get(rec["exp"], rec["exp"])
            if keep_scores:
                rec["test_scores"] = np.frombuffer(base64.b64decode(r["test_scores"]), dtype=np.float32)
            rows.append(rec)
    return pd.DataFrame(rows)


def pair(a: pd.DataFrame, b: pd.DataFrame, col="test_auc"):
    a = a[["fold", "seed", col]].rename(columns={col: "auc_a"})
    b = b[["fold", "seed", col]].rename(columns={col: "auc_b"})
    if b.groupby("fold").seed.nunique().max() == 1 and a.groupby("fold").seed.nunique().max() > 1:
        m = a.merge(b.drop(columns="seed"), on="fold")          # deterministic comparator (one run per fold): pair with every seed
    else:
        m = a.merge(b, on=["fold", "seed"])
    m["d"] = m.auc_a - m.auc_b
    return m


def two_level_boot(cells, B=5000, seed=0):
    rng = np.random.default_rng(seed); folds = sorted(cells.fold.unique())
    by = [cells.loc[cells.fold == f, "d"].to_numpy() for f in folds]; out = np.empty(B)
    for i in range(B):
        vals = [by[j][rng.integers(0, len(by[j]), len(by[j]))] for j in rng.integers(0, len(folds), len(folds))]
        out[i] = np.concatenate(vals).mean()
    return out


def summarize(cells, B=5000):
    if len(cells) == 0:
        return dict(n=0)
    bs = two_level_boot(cells, B); fm = cells.groupby("fold").d.mean(); nf = len(fm)
    se = fm.std(ddof=1) / math.sqrt(nf) if nf > 1 else np.nan; t = stats.t.ppf(0.975, nf - 1) if nf > 1 else np.nan
    return dict(n=len(cells), mean_a=cells.auc_a.mean(), mean_b=cells.auc_b.mean(), diff=cells.d.mean(),
                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_one_sided=max((bs <= 0).mean(), 1 / B),
                p_two_sided=min(1.0, 2 * min(max((bs <= 0).mean(), 1 / B), max((bs >= 0).mean(), 1 / B))),
                fold_t_lo=fm.mean() - t * se, fold_t_hi=fm.mean() + t * se, folds_a_ahead=int((fm > 0).sum()), n_folds=nf)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def verdict(row, margin_eq=0.005, two_sided=True, alpha=0.05):
    """Plain-language label for one comparison after Holm."""
    p = row["p_holm"]
    if p < alpha and row["fold_t_lo"] > 0:
        return "A better"
    if p < alpha and row["fold_t_hi"] < 0:
        return "B better"
    if row["ci_lo"] > -margin_eq and row["ci_hi"] < margin_eq:
        return "same (within ±0.005)"
    return "no clear difference"


def mean_table(df, index, columns=None, col="test_auc"):
    return df.pivot_table(index=index, columns=columns, values=col, aggfunc="mean").round(4)
