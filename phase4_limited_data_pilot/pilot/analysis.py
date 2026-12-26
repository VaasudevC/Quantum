"""Tables for the small-group study. One comparison = two models trained on the same patients and tested on the same patients."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pilot import models as M
from pilot.run import load

MIN_GAIN = 0.005           # smallest gain that counts, the same as in our earlier studies (QB.md)


def frame(folder="small"):
    d = pd.DataFrame(load(folder))
    return d.drop(columns=["scores"]) if len(d) else d


def complete(d):
    """Keep only patient groups on which every model has finished, so averages compare like with like."""
    k = ["task", "n", "fold", "draw"]; full = d.groupby(k).model.transform("nunique") == d.model.nunique()
    return d[full]


def paired(d, a, b, B=5000):
    """AUC of a minus AUC of b, paired by patient group. Bootstrap: redraw folds, then groups inside each fold."""
    p = d[d.model.isin([a, b])].pivot_table(index=["fold", "draw"], columns="model", values="test_auc")
    if a not in p or b not in p or len(p.dropna()) == 0:
        return None
    p = p.dropna(); x = p[a] - p[b]; by = [g.to_numpy() for _, g in x.groupby(level="fold")]; rng = np.random.default_rng(0)
    bs = [np.mean([rng.choice(by[k], len(by[k])).mean() for k in rng.integers(len(by), size=len(by))]) for _ in range(B)]
    return dict(diff=x.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), groups=len(x))


def best_classical(d, same_features=False):
    """Highest average test AUC among the classical models: the hardest rival we can name.
    same_features=True leaves out the models that used all 249 features."""
    pool = [m for m in M.CLASSICAL if not (same_features and m.endswith("_all"))]
    return d[d.model.isin(pool)].groupby("model").test_auc.mean().idxmax()


def scoreboard(d, quantum=("vqc_lead", "qk_lead")):
    """One row per question, size and quantum model: against the best classical model and against its own controls."""
    out = []
    for (t, n), g in d.groupby(["task", "n"]):
        b, b32 = best_classical(g), best_classical(g, True)
        for q in quantum:
            r = dict(task=t, n=n, quantum=q, best_classical=b)
            for lab, other in (("vs_best", b), ("vs_best_same_features", b32), ("vs_lr2_twin", "lr2"), ("vs_same_size", "quad"), ("vs_xgb_same_inputs", "xgb"), ("vs_no_entanglement", q + "_noent"), ("vs_shuffled_leads", q + "_shuf")):
                z = paired(g, q, other); r.update({lab: z["diff"], lab + "_lo": z["lo"], lab + "_hi": z["hi"], "groups": z["groups"]})
            out.append(r)
    return pd.DataFrame(out)


def go_table(s):
    """The rule from PLAN.md, checked at every pair of neighbouring sizes."""
    s = s.copy(); s["passed"] = (s.vs_best >= MIN_GAIN) & (s.vs_no_entanglement > 0) & (s.vs_shuffled_leads > 0); out = []
    for (t, q), g in s.sort_values("n").groupby(["task", "quantum"]):
        k = g.passed.to_numpy(); out.append(dict(task=t, quantum=q, sizes_passed=[int(v) for v in g.n[k]], GO=bool((k[:-1] & k[1:]).any())))
    return pd.DataFrame(out)


def patients_needed(d, target):
    """Patients each model needs to reach `target`, read along its average curve. None = not reached."""
    out = {}
    for m, g in d.groupby("model"):
        c = g.groupby("n").test_auc.mean().cummax(); x, y = np.log(c.index.to_numpy(float)), c.to_numpy()
        if y[-1] < target:
            out[m] = None
        elif y[0] >= target:
            out[m] = int(c.index[0])
        else:
            i = int(np.argmax(y >= target)); out[m] = int(round(np.exp(x[i - 1] + (target - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))))
    return out
