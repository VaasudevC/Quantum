"""Every model in the pilot. All are tuned the same way: 3-fold cross-validation inside the training patients, choosing
among a small fixed list of settings. No model sees the test patients while tuning.

QUANTUM
    vqc_lead        one qubit per lead, brick-wall links, reads single qubits AND neighbouring pairs   <- main model
    vqc_lead_noent  the same without CNOTs                         (does entanglement matter?)
    vqc_lead_shuf   the same with leads placed on the wrong qubits (does the lead layout matter?)
    vqc_poster      the poster circuit (ring, single-qubit readout) on the same 32 features
    qk_lead         quantum kernel with the same encoding and brick-wall, then an SVM
    qk_lead_noent, qk_lead_shuf     its two controls
CLASSICAL, same 32 features
    lr, lr_pairs, quad, lr2, svm_rbf, gp, rf, xgb
    quad is the size-matched rival: 66 learned numbers (the circuit has 88), trained exactly like the circuit
    lr_pairs adds products of neighbouring leads: the information the pair readout gives the circuit
    lr2 adds all products of two features. Our earlier work found the poster circuit is 98.6% such a function (FINDINGS.md)
    gp (Gaussian process) was the best classical model at very small sizes (SMALLDATA.md)
CLASSICAL, all 249 features (a tougher test: they may use everything)
    lr_all, rf_all, xgb_all
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

from pilot import data as D, fast
from pilot.circuit import circuit

SCALE = np.pi / 6
LR, BATCH = 0.03, 512
CHECKS_SMALL, CHECKS_ALL = (25, 50, 100, 200), (100, 200, 400, 800)     # training lengths tried for small groups / all patients
QUANTUM = ("vqc_lead", "vqc_lead_noent", "vqc_lead_shuf", "vqc_poster", "qk_lead", "qk_lead_noent", "qk_lead_shuf")
CLASSICAL = ("lr", "lr_pairs", "quad", "lr2", "svm_rbf", "gp", "rf", "xgb", "lr_all", "rf_all", "xgb_all")


def folds3(y):
    return list(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(y)), y))


# ---------------------------------------------------------------- trainable circuit
class LeadVQC:
    def __init__(self, entangler="brick", readout="z+nn", use_fast=None):
        self.C = circuit(8, 4, entangler); self.readout = readout; self.fast = fast.AVAILABLE if use_fast is None else use_fast
        self.signs = self.C.signs[readout]; self.n_obs = len(self.signs); self.n_params = self.C.n_ansatz + self.n_obs + 1

    def init(self, seed):
        p = np.random.default_rng(seed).normal(scale=0.1, size=self.n_params); p[-1] = 0
        return p

    def parts(self, p):
        a = self.C.n_ansatz
        return p[:a], p[a:-1], p[-1]

    def expectations(self, T, th):
        if self.fast:
            return fast.expectations(SCALE * T, th, 8, 4, self.C.zsign, self.C.ring, self.signs)
        return self.C.expectations(self.C.forward(SCALE * T, th), self.readout)

    def decision(self, T, p):
        th, w, b = self.parts(p)
        return self.expectations(np.ascontiguousarray(T), th) @ w + b

    def loss_grad(self, p, T, y, l2, cw=None):
        """Class-balanced cross-entropy + l2 * |readout weights|^2, with exact gradients. cw = (weight of 0, weight of 1)."""
        th, w, b = self.parts(p); n = len(y); cw = class_weights(y) if cw is None else cw; sw = np.where(y == 1, cw[1], cw[0])
        if self.fast:
            f, g, gw, gb = fast.step(SCALE * T, th, w, b, y.astype(float), sw, 8, 4, self.C.zsign, self.C.ring, self.C.ring_inv, self.signs)
        else:
            A = SCALE * T; psi = self.C.forward(A, th); z = self.C.expectations(psi, self.readout); f = z @ w + b
            r = sw * (1 / (1 + np.exp(-f)) - y) / n; g = self.C.backward(psi, np.outer(r, w), A, th, self.readout); gw = z.T @ r; gb = r.sum()
        return float((sw * (np.logaddexp(0, f) - y * f)).mean() + l2 * (w @ w)), np.concatenate([g, gw + 2 * l2 * w, [gb]])

    def train(self, T, y, l2, seed, checks):
        """Adam. Full batch up to 512 patients, random batches of 512 above. Yields (steps, parameters) at each checkpoint."""
        p = self.init(seed); m = np.zeros_like(p); v = np.zeros_like(p); rng = np.random.default_rng([seed, 1]); cw = class_weights(y)
        for t in range(1, max(checks) + 1):
            i = slice(None) if len(y) <= BATCH else rng.choice(len(y), BATCH, replace=False)
            _, g = self.loss_grad(p, T[i], y[i], l2, cw)
            m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
            p = p - LR * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
            if t in checks:
                yield t, p


class QuadModel(LeadVQC):
    """Size-matched classical model: w.x + b + a (u.x)^2, 66 numbers. It inherits the circuit's training loop unchanged."""
    def __init__(self):
        self.n_params = 66

    def init(self, seed):
        p = np.random.default_rng(seed).normal(scale=0.1, size=66); p[32] = 0
        return p

    def decision(self, T, p):
        return T @ p[:32] + p[32] + p[33] * (T @ p[34:]) ** 2

    def loss_grad(self, p, T, y, l2, cw=None):
        n = len(y); cw = class_weights(y) if cw is None else cw; sw = np.where(y == 1, cw[1], cw[0]); h = T @ p[34:]; f = self.decision(T, p)
        q = sw * (expit(f) - y) / n; pen = np.r_[p[:32], 0, 0, p[34:]]
        g = np.concatenate([T.T @ q, [q.sum(), q @ h ** 2], T.T @ (2 * p[33] * h * q)])
        return float((sw * (np.logaddexp(0, f) - y * f)).mean() + l2 * (pen @ pen)), g + 2 * l2 * pen


def class_weights(y):
    n = len(y); return n / (2 * (n - y.sum())), n / (2 * y.sum())


def fit_adam(m, T, y, Te, seed):
    """Tune the number of steps and the penalty of model m by cross-validation, then train on the whole group."""
    checks = CHECKS_SMALL if len(y) <= BATCH else CHECKS_ALL; cv = {}
    for l2 in (0.0, 0.01):
        for a, b in folds3(y):
            for t, p in m.train(T[a], y[a], l2, seed, checks):
                cv.setdefault((l2, t), []).append(roc_auc_score(y[b], m.decision(T[b], p)))
    (l2, t), auc = max(((k, np.mean(v)) for k, v in cv.items()), key=lambda q: q[1])
    p = dict(m.train(T, y, l2, seed, checks))[t]
    return m.decision(Te, p), float(auc), dict(l2=l2, steps=t), m.n_params


# ---------------------------------------------------------------- kernels
def q_states(T, scale, entangler):
    C = circuit(8, 4, entangler); return C.forward(scale * T, np.zeros(C.n_ansatz))


def fit_kernel(kernels, y):
    """kernels: {name: (K_train, K_test_train)}. Pick kernel and C by cross-validation."""
    best = (-1,)
    for name, (K, Kt) in kernels.items():
        for c in (0.1, 1, 10, 100):
            a = np.mean([roc_auc_score(y[v], SVC(C=c, kernel="precomputed", class_weight="balanced").fit(K[np.ix_(t, t)], y[t])
                                       .decision_function(K[np.ix_(v, t)])) for t, v in folds3(y)])
            if a > best[0]:
                best = (a, name, c)
    a, name, c = best; K, Kt = kernels[name]
    return SVC(C=c, kernel="precomputed", class_weight="balanced").fit(K, y).decision_function(Kt), float(a), dict(kernel=name, C=c), None


def fit_qk(T, y, Te, entangler):
    ks = {}
    for nm, s in (("pi/8", np.pi / 8), ("pi/6", np.pi / 6), ("pi/4", np.pi / 4)):
        P, Q = q_states(T, s, entangler), q_states(Te, s, entangler)
        ks[nm] = (np.abs(P @ P.conj().T) ** 2, np.abs(Q @ P.conj().T) ** 2)
    return fit_kernel(ks, y)


def fit_rbf(T, y, Te):
    d = lambda A, B: np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)
    g0 = 1 / (T.shape[1] * T.var()); DD, DT = d(T, T), d(Te, T)
    return fit_kernel({f"{m}": (np.exp(-m * g0 * DD), np.exp(-m * g0 * DT)) for m in (0.1, 0.3, 1)}, y)


# ---------------------------------------------------------------- other classical models
def neighbour_products(T):
    R = T.reshape(len(T), len(D.KINDS), 8); return np.hstack([T, (R[:, :, :-1] * R[:, :, 1:]).reshape(len(T), -1)])


def fit_gp(T, y, Te):
    """Gaussian process. Its length scale is tuned by maximum likelihood, so no grid is needed; the CV score is for information."""
    def make():
        return GaussianProcessClassifier(ConstantKernel(1.0) * RBF(np.sqrt(T.shape[1])), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv = np.mean([roc_auc_score(y[v], make().fit(T[t], y[t]).predict_proba(T[v])[:, 1]) for t, v in folds3(y)])
        return make().fit(T, y).predict_proba(Te)[:, 1], float(cv), {}, None


def grid(name):
    if name == "lr2":
        return [(dict(C=c), lambda c=c: make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                 LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))) for c in (1e-4, 3e-4, .001, .003, .01, .03, .1, 1)]
    if name.startswith("lr"):
        return [(dict(C=c), lambda c=c: LogisticRegression(C=c, max_iter=5000, class_weight="balanced")) for c in (.001, .003, .01, .03, .1, .3, 1, 10)]
    if name.startswith("rf"):
        return [(dict(leaf=l, mf=f), lambda l=l, f=f: RandomForestClassifier(300, min_samples_leaf=l, max_features=f, class_weight="balanced",
                 random_state=0, n_jobs=1)) for l in (1, 3, 8) for f in ("sqrt", 0.3)]
    import xgboost as xgb
    return [(dict(depth=d, trees=n, mcw=w), lambda d=d, n=n, w=w: xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=.05, subsample=.8,
             colsample_bytree=.5, min_child_weight=w, reg_lambda=1, n_jobs=1, random_state=0, tree_method="hist"))
            for d in (2, 4) for n in (100, 300) for w in (1, 5)]


def fit_grid(name, X, y, Xe):
    best = (-1,)
    for hp, make in grid(name):
        a = np.mean([roc_auc_score(y[v], make().fit(X[t], y[t]).predict_proba(X[v])[:, 1]) for t, v in folds3(y)])
        if a > best[0]:
            best = (a, hp, make)
    m = best[2]().fit(X, y)
    return m.predict_proba(Xe)[:, 1], float(best[0]), best[1], (X.shape[1] + 1 if name in ("lr", "lr_pairs", "lr_all") else None)


def _fit(name, T, y, Te, seed):
    if name == "quad":
        return fit_adam(QuadModel(), T, y, Te, seed)
    ent = "none" if name.endswith("_noent") else "brick"
    if name == "vqc_poster":
        return fit_adam(LeadVQC("ring", "z"), T, y, Te, seed)
    if name.startswith("vqc"):
        return fit_adam(LeadVQC(ent, "z+nn"), T, y, Te, seed)
    if name.startswith("qk"):
        return fit_qk(T, y, Te, ent)
    if name == "svm_rbf":
        return fit_rbf(T, y, Te)
    if name == "gp":
        return fit_gp(T, y, Te)
    if name == "lr_pairs":
        T, Te = neighbour_products(T), neighbour_products(Te)
    return fit_grid(name, T, y, Te)


def fit(name, task, half, fold, draw, n):
    """Train one model on one patient group and test it on the unseen fold. Returns a result row.

    For n = ALL the scores cover EVERY patient of the test fold, healthy or not, so that the heads can be combined.
    """
    if name not in QUANTUM + CLASSICAL:
        raise KeyError(name)
    tr, te = D.group(task, half, fold, draw, n); y = D.labels(task); out = D.fold_rows(half, fold)[1] if n == D.ALL else te
    X = D.matrix("all249" if name.endswith("_all") else "lead32"); sc = D.Scaler(X[tr]); T, To = sc(X[tr]), sc(X[out])
    if name.endswith("_shuf"):
        p = D.shuffled_leads(fold, draw); T, To = D.reorder(T, p), D.reorder(To, p)
    s, cv, hp, k = _fit(name, T, y[tr], To, 1000 * fold + draw)
    known = y[out] >= 0
    return dict(test_auc=float(roc_auc_score(y[out][known], s[known])), cv_auc=cv, hp=hp, n_params=k, n_train=len(tr), n_test=int(known.sum()),
                n_test_pos=int((y[out] == 1).sum()), scores=[round(float(v), 5) for v in s])
