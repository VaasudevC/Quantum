"""The poster's feature selectors (teammate report, Results_PTB_XL_update.html, section 4).

Every selector is fitted on the inner-training rows only and returns either a ranking of the 249 features (best first) or,
for pca / pls, a projection to new components. k features = the first k of the ranking.

    l1           order in which features enter an L1-logistic model as the penalty relaxes      (campaign code, unchanged)
    cohen_dedup  |Cohen's d|, skipping features with |r| >= 0.80 to one already chosen          (campaign code, unchanged)
    mi           mutual information with the label, with the same |r| < 0.80 redundancy filter
    qsep         "quantum-aware": how far apart the two classes end up on the Bloch sphere after a single-qubit
                 Ry(scale * tanh z) encoding of that one feature (trace distance of the class-average states)
    consensus    stability screen (features that stay in the top 64 across bootstrap resamples), then the average rank
                 of l1, mi and qsep
    consensus_tuned  weighted average rank of l1, mi and qsep; weights chosen on the VALIDATION split at k = 8 by
                 successive halving with a small VQC, then reused at every k (as in the poster)
    pca, pls     mix all features into new components (not interpretable)
    random       null baseline

IMPORTANT: the poster's own code for mi, qsep, consensus and consensus_tuned is not in the project folder. Those four are
rebuilt here from the report's one-line descriptions. l1, cohen_dedup, pca, pls and random are the campaign's code. Ask the
teammate for the original code to confirm; until then, label the four as reconstructions.
"""
from __future__ import annotations
import hashlib, json, os
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

KMAX = 32
POSTER_SELECTORS = ("l1", "mi", "qsep", "cohen_dedup", "consensus", "consensus_tuned", "pca", "pls", "random")
RECONSTRUCTED = ("mi", "qsep", "consensus", "consensus_tuned")


@dataclass
class Selection:
    name: str
    kind: str                                  # rank | proj
    order: list = field(default_factory=list)
    W: np.ndarray | None = None
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def transform(self, Z, k):
        if self.kind == "rank":
            return Z[:, list(self.order[:k])]
        return (Z @ self.W[:, :k] - self.mu[:k]) / self.sd[:k]

    def names(self, feats, k):
        return [feats[j] for j in self.order[:k]] if self.kind == "rank" else [f"{self.name}_c{j}" for j in range(k)]


# ---- campaign selectors (unchanged code from cloud_repo/scale_cv.py) -------------------------------------------------
def l1_order(Z, y):
    first = np.full(Z.shape[1], np.inf)
    for i, C in enumerate(np.logspace(-4, 0, 40)):
        c = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000, random_state=0).fit(Z, y).coef_[0]
        new = (np.abs(c) > 1e-8) & np.isinf(first)
        first[new] = i - 1e-6 * np.abs(c[new])
        if np.isfinite(first).sum() >= 40:
            break
    rest = np.argsort(-np.abs(LogisticRegression(max_iter=3000).fit(Z, y).coef_[0]))
    order = [int(j) for j in np.argsort(first) if np.isfinite(first[j])]
    return order + [int(j) for j in rest if j not in order]


def _dedup(score, Z, r_max=0.8):
    R = np.nan_to_num(np.abs(np.corrcoef(Z, rowvar=False)))
    acc, skipped = [], []
    for j in np.argsort(-np.asarray(score), kind="stable"):
        (acc if all(R[j, i] < r_max for i in acc) else skipped).append(int(j))
    return acc + skipped


def cohen_d(Z, y):
    a, b = Z[y == 1], Z[y == 0]
    sp = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    return np.abs((a.mean(0) - b.mean(0)) / np.where(sp > 0, sp, 1))


def cohen_dedup_order(Z, y, r_max=0.8):
    # identical to scale_cv.cohen_dedup_order (np.argsort default kind; ties do not occur in practice)
    d = cohen_d(Z, y)
    R = np.nan_to_num(np.abs(np.corrcoef(Z, rowvar=False)))
    acc, skipped = [], []
    for j in np.argsort(-d):
        (acc if all(R[j, i] < r_max for i in acc) else skipped).append(int(j))
    return acc + skipped


# ---- reconstructed poster selectors -----------------------------------------------------------------------------------
def mi_score(Z, y):
    from sklearn.feature_selection import mutual_info_classif
    return mutual_info_classif(Z, y, n_neighbors=3, random_state=0)


def qsep_score(Z, y, scale):
    """Single-qubit encoding a = scale * tanh(z): the qubit's Bloch vector is (sin a, 0, cos a). The two classes' average
    states differ by half the distance between their average Bloch vectors (trace distance). 0 = indistinguishable."""
    a = scale * np.tanh(Z)
    dx = np.sin(a[y == 1]).mean(0) - np.sin(a[y == 0]).mean(0)
    dz = np.cos(a[y == 1]).mean(0) - np.cos(a[y == 0]).mean(0)
    return 0.5 * np.sqrt(dx ** 2 + dz ** 2)


def _ranks(order):
    r = np.empty(len(order)); r[np.asarray(order)] = np.arange(len(order)); return r


def base_rankings(Z, y, scale):
    return {"l1": l1_order(Z, y), "mi": _dedup(mi_score(Z, y), Z), "qsep": _dedup(qsep_score(Z, y, scale), Z)}


def consensus_order(Z, y, scale, n_boot=5, top=64, keep=0.5, seed=0):
    """Stability screen: on n_boot half-size stratified resamples, record how often each feature is in the top `top` of
    l1, mi and qsep. Features in the top set at least `keep` of the time pass the screen. Passing features are ranked
    by their mean rank across the three full-data rankings; the rest follow in the same order."""
    rng = np.random.default_rng(seed); hits = np.zeros(Z.shape[1]); n_draws = 0
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=int((y == c).sum()) // 2, replace=False) for c in (0, 1)])
        for o in base_rankings(Z[idx], y[idx], scale).values():
            hits[o[:top]] += 1; n_draws += 1
    stab = hits / n_draws
    full = base_rankings(Z, y, scale)
    mean_rank = np.mean([_ranks(o) for o in full.values()], axis=0)
    passed = [int(j) for j in np.argsort(mean_rank, kind="stable") if stab[j] >= keep]
    rest = [int(j) for j in np.argsort(mean_rank, kind="stable") if stab[j] < keep]
    return passed + rest, dict(stability=stab.tolist(), n_passed=len(passed))


WEIGHTS = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]   # 15 points on the simplex, step 0.25


def weighted_order(full, w):
    score = w[0] * _ranks(full["l1"]) + w[1] * _ranks(full["mi"]) + w[2] * _ranks(full["qsep"])
    return [int(j) for j in np.argsort(score, kind="stable")]


def consensus_tuned_order(Z_tr, y_tr, Z_va, y_va, scale, k_tune=8, rounds=((50, 5), (150, 2), (300, 1)), seed=0):
    """Successive halving over the 15 weight settings: score all 15 with a small VQC (8 qubits, 1 layer, k = 8) trained for
    50 steps on the inner-training rows and judged by VALIDATION AUC; keep the best 5 and train them for 150 steps; keep the
    best 2 and train them for 300 steps; the winner's weights are used. Test data are never used."""
    from qecg.models import VQC, train_traced
    full = base_rankings(Z_tr, y_tr, scale)
    alive = list(range(len(WEIGHTS))); log = []
    for steps, n_keep in rounds:
        scores = []
        for i in alive:
            o = weighted_order(full, WEIGHTS[i])
            T_tr, T_va = np.tanh(Z_tr[:, o[:k_tune]]), np.tanh(Z_va[:, o[:k_tune]])
            m = VQC(k_tune, scale, n=k_tune, L=1)
            r = train_traced(m, T_tr, y_tr, T_va, y_va, T_va, y_va, steps, 1000, 0.01, seed)
            scores.append((r["best_val"], i))
        scores.sort(reverse=True); log.append([(round(s, 5), WEIGHTS[i]) for s, i in scores])
        alive = [i for _, i in scores[:n_keep]]
    w = WEIGHTS[alive[0]]
    return weighted_order(full, w), dict(weights=dict(l1=w[0], mi=w[1], qsep=w[2]), halving_log=log)


# ---- projections and null ----------------------------------------------------------------------------------------------
def pca_W(Z):
    _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    W = Vt[:KMAX].T
    for j in range(W.shape[1]):
        if W[np.argmax(np.abs(W[:, j])), j] < 0:
            W[:, j] = -W[:, j]
    return W


def pls_W(Z, y):
    from sklearn.cross_decomposition import PLSRegression
    return PLSRegression(n_components=KMAX, scale=False, max_iter=1000).fit(Z, y.astype(float)).x_rotations_


# ---- entry point with an on-disk cache ---------------------------------------------------------------------------------
def cache_dir() -> Path:
    d = Path(os.environ.get("QECG_CACHE", Path.home() / ".cache" / "qecg")); d.mkdir(parents=True, exist_ok=True); return d


def fit(name, Z, y, tr, va, fold, scale, tag=None):
    """Fit selector `name` on inner-training rows `tr` (validation rows `va` are used ONLY by consensus_tuned).
    `tag` (e.g. "shuffled") only separates cache entries fitted on altered labels; None keeps the original cache keys."""
    kd = dict(name=name, fold=fold, scale=round(scale, 12), tr=hashlib.sha1(np.asarray(tr).tobytes()).hexdigest()[:16],
              va=hashlib.sha1(np.asarray(va).tobytes()).hexdigest()[:16] if name == "consensus_tuned" else None, v=2)
    if tag is not None:
        kd["tag"] = tag
    key = json.dumps(kd, sort_keys=True)
    path = cache_dir() / "sel" / (name + "_" + hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")
    if path.exists():
        d = json.loads(path.read_text())
        if d["kind"] == "rank":
            return Selection(name, "rank", order=d["order"], info=d.get("info", {}))
        return Selection(name, "proj", W=np.array(d["W"]), mu=np.array(d["mu"]), sd=np.array(d["sd"]))
    Zt, yt = Z[tr], y[tr]; info = {}
    if name == "l1":
        order = l1_order(Zt, yt)
    elif name == "cohen_dedup":
        order = cohen_dedup_order(Zt, yt)
    elif name == "mi":
        order = _dedup(mi_score(Zt, yt), Zt)
    elif name == "qsep":
        order = _dedup(qsep_score(Zt, yt, scale), Zt)
    elif name == "consensus":
        order, info = consensus_order(Zt, yt, scale)
    elif name == "consensus_tuned":
        order, info = consensus_tuned_order(Zt, yt, Z[va], y[va], scale)
    elif name == "random":
        order = [int(j) for j in np.random.default_rng(1000 + fold).permutation(Z.shape[1])]
    elif name in ("pca", "pls"):
        W = pca_W(Zt) if name == "pca" else pls_W(Zt, yt)
        P = Zt @ W; mu, sd = P.mean(0), P.std(0); sd[sd < 1e-12] = 1.0
        sel = Selection(name, "proj", W=W, mu=mu, sd=sd)
        _write(path, dict(kind="proj", W=W.tolist(), mu=mu.tolist(), sd=sd.tolist()))
        return sel
    else:
        raise KeyError(f"unknown selector {name}; poster selectors are {POSTER_SELECTORS}")
    order = [int(j) for j in order]
    assert sorted(order) == list(range(Z.shape[1])), name
    _write(path, dict(kind="rank", order=order, info=info))
    return Selection(name, "rank", order=order, info=info)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)
