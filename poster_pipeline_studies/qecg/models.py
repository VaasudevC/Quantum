"""Models and the training loop.

VQC: angle = scale * tanh(z) (scale = pi/6 here), n qubits x L layers, linear readout on the n values <Z_i>:
     score = w . <Z> + b  ->  sigmoid  ->  P(MI).
     Trainable parameters = (2nL + n) circuit + n readout weights + 1 bias = 2nL + 2n + 1  (81 for 8 qubits x 4 layers).

How features are loaded into the layers (`loading=`):
    "sequential"  the poster's data re-uploading: layer 1 gets features 1-8, layer 2 features 9-16, ...
                  so k = n * L new features (more layers = more features).
    "repeat"      the same n features are loaded again in every layer, so k = n for any L
                  (more layers = more depth only; this isolates the effect of layers).

Training (identical to the campaign, cloud_repo/ieee/models.py): class-weighted cross-entropy, Adam (lr 0.01), minibatches
of 1,000, exact gradients. Validation AUC is checked every 25 steps; the parameters with the best validation AUC are kept
(that is the "best checkpoint"). Test AUC is recorded at every checkpoint for transparency only.

Classical comparators trained with the SAME loop and inputs tanh(z):
    LinearAdam  b + w.x                                         (k+1 params)
    QuadAdam    b + w.x + sum_r c_r (u_r . x)^2  (rank-r quadratic, size chosen to match the VQC's parameter count)
sklearn comparators tuned by 3-fold patient-grouped CV inside the training rows: lr, lr2 (degree-2), xgb.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score

from qecg.circuit import circuit

CKPT_EVERY = 25


class VQC:
    def __init__(self, k, scale, n=8, L=4, loading="sequential", entangler="ring"):
        self.C = circuit(n, L, entangler); self.n, self.L = n, L
        self.k, self.s0, self.loading = k, scale, loading
        if loading == "sequential":
            assert k <= n * L, f"{k} features need at least {-(-k // n)} layers on {n} qubits"
        elif loading == "repeat":
            assert k == n, "repeat loading uses exactly n features (one per qubit), re-loaded in every layer"
        else:
            raise ValueError(loading)
        self.n_obs = n
        self.n_params = self.C.n_ansatz + n + 1

    def init(self, rng):
        return np.concatenate([rng.normal(scale=0.1, size=self.C.n_ansatz), rng.normal(scale=0.1, size=self.n_obs), [0.0]])

    def split(self, p):
        na = self.C.n_ansatz
        return p[:na], p[na:na + self.n_obs], p[na + self.n_obs]

    def angles(self, T):
        if self.loading == "repeat":
            return np.tile(self.s0 * T[:, :self.n], (1, self.L))
        A = np.zeros((T.shape[0], self.C.n_slots)); A[:, :self.k] = self.s0 * T[:, :self.k]; return A

    def states(self, T, p):
        th, _, _ = self.split(p)
        return self.C.forward(self.angles(T), th)

    def decision(self, T, p, chunk=4000):
        th, w, b = self.split(p); out = []
        for i in range(0, len(T), chunk):
            z = self.C.expectations(self.C.forward(self.angles(T[i:i + chunk]), th))
            out.append(z @ w + b)
        return np.concatenate(out)

    def proba(self, T, p):
        return 1 / (1 + np.exp(-self.decision(T, p)))

    def loss_grad(self, p, T, y, cw):
        th, w, b = self.split(p); A = self.angles(T)
        psi = self.C.forward(A, th); z = self.C.expectations(psi)
        q = np.clip(1 / (1 + np.exp(-(z @ w + b))), 1e-7, 1 - 1e-7)
        sw = np.where(y == 1, cw[1], cw[0]); r = sw * (q - y) / len(y)
        loss = float((sw * -(y * np.log(q) + (1 - y) * np.log(1 - q))).mean())
        return loss, np.concatenate([self.C.backward(psi, np.outer(r, w), A, th), z.T @ r, [r.sum()]])


class LinearAdam:
    def __init__(self, k):
        self.k = k; self.n_params = k + 1

    def init(self, rng):
        return np.concatenate([rng.normal(scale=0.1, size=self.k), [0.0]])

    def decision(self, X, p):
        return X @ p[:self.k] + p[self.k]

    def proba(self, X, p):
        return 1 / (1 + np.exp(-self.decision(X, p)))

    def loss_grad(self, p, X, y, cw):
        f = self.decision(X, p); q = np.clip(1 / (1 + np.exp(-f)), 1e-7, 1 - 1e-7)
        sw = np.where(y == 1, cw[1], cw[0]); r = sw * (q - y) / len(y)
        return float((sw * -(y * np.log(q) + (1 - y) * np.log(1 - q))).mean()), np.concatenate([X.T @ r, [r.sum()]])


class QuadAdam(LinearAdam):
    def __init__(self, k, r):
        self.k, self.r = k, r; self.n_params = 1 + k + r * (k + 1)

    def init(self, rng):
        return np.concatenate([rng.normal(scale=0.1, size=self.k), [0.0], rng.normal(scale=0.1, size=self.r * self.k),
                               rng.normal(scale=0.1, size=self.r)])

    def _sp(self, p):
        k, r = self.k, self.r
        return p[:k], p[k], p[k + 1:k + 1 + r * k].reshape(r, k), p[k + 1 + r * k:]

    def decision(self, X, p):
        w, b, U, c = self._sp(p); P = X @ U.T; return X @ w + b + (P ** 2) @ c

    def loss_grad(self, p, X, y, cw):
        w, b, U, c = self._sp(p); P = X @ U.T; f = X @ w + b + (P ** 2) @ c
        q = np.clip(1 / (1 + np.exp(-f)), 1e-7, 1 - 1e-7)
        sw = np.where(y == 1, cw[1], cw[0]); r = sw * (q - y) / len(y)
        gU = ((2 * P * c[None, :]) * r[:, None]).T @ X
        g = np.concatenate([X.T @ r, [r.sum()], gU.ravel(), (P ** 2).T @ r])
        return float((sw * -(y * np.log(q) + (1 - y) * np.log(1 - q))).mean()), g


def pm_rank(k, budget):
    """Largest rank r with 1 + k + r(k+1) <= budget (at least 1): the parameter-matched quadratic."""
    return max(1, (budget - 1 - k) // (k + 1))


def train_traced(m, X_tr, y_tr, X_va, y_va, X_te, y_te, steps, batch, lr, seed):
    """Adam loop, identical to cloud_repo/ieee/models.train_traced (same random numbers, same best-checkpoint rule)."""
    rng = np.random.default_rng(seed); p = m.init(rng)
    n = len(y_tr); cw = np.array([n / (2 * (n - y_tr.sum())), n / (2 * y_tr.sum())])
    mo = np.zeros_like(p); vo = np.zeros_like(p); best = (-1.0, p.copy(), 0)
    ts, tv, tt = [], [], []
    for t in range(1, steps + 1):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        _, g = m.loss_grad(p, X_tr[idx], y_tr[idx], cw)
        mo = .9 * mo + .1 * g; vo = .999 * vo + .001 * g * g
        p = p - lr * (mo / (1 - .9 ** t)) / (np.sqrt(vo / (1 - .999 ** t)) + 1e-8)
        if t % CKPT_EVERY == 0 or t == steps:
            auc = roc_auc_score(y_va, m.proba(X_va, p))
            ts.append(t); tv.append(float(auc)); tt.append(float(roc_auc_score(y_te, m.proba(X_te, p))))
            if auc > best[0]:
                best = (auc, p.copy(), t)
    return dict(best_val=float(best[0]), best_step=int(best[2]), best_params=best[1],
                trace_steps=ts, trace_val=tv, trace_test=tt, final_params=p)


# ---- sklearn comparators (same grids as the campaign) ------------------------------------------------------------------
def _grid(name):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    if name == "lr":
        return [(dict(C=c), lambda c=c: LogisticRegression(C=c, max_iter=3000)) for c in (0.01, 0.1, 1, 10)]
    if name == "lr2":
        return [(dict(C=c), lambda c=c: make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                                      LogisticRegression(C=c, max_iter=3000))) for c in (0.001, 0.01, 0.1, 1)]
    if name == "xgb":
        import xgboost as xgb
        return [(dict(d=d, n=n_), lambda d=d, n_=n_: xgb.XGBClassifier(n_estimators=n_, max_depth=d, learning_rate=0.05, reg_lambda=1.0,
                                                                         tree_method="hist", n_jobs=1, random_state=0, eval_metric="logloss"))
                for d in (3, 6) for n_ in (200, 500)]
    raise KeyError(name)


def fit_sklearn(name, X, y, groups, X_te):
    from sklearn.model_selection import StratifiedGroupKFold
    grid = _grid(name)
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, groups))
    res = []
    for cfg, make in grid:
        a = [roc_auc_score(y[iv], make().fit(X[it], y[it]).predict_proba(X[iv])[:, 1]) for it, iv in inner]
        res.append((float(np.mean(a)), cfg, make))
    best = max(res, key=lambda r: r[0])
    m = best[2]().fit(X, y)
    return dict(cv_auc=best[0], hp=best[1], test_scores=m.predict_proba(X_te)[:, 1])
