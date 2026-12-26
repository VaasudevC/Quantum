"""python -m tests.test_pilot   (under a minute). Stops with an error if anything is wrong."""
import numpy as np
from pilot import data as D, fast, models as M
from pilot.circuit import circuit, cnot_pairs

t = D.table(); assert t.patient_id.is_unique and len(t) == 13421
assert D.wall_label({"IMI": 100.0}, "inferior") == 1 and D.wall_label({"IMI": 15.0}, "inferior") == -1 and D.wall_label({"IMI": 0.0}, "inferior") == -1
assert D.wall_label({"IMI": 100.0}, "anterior") == 0 and D.wall_label({"ILMI": 50.0}, "lateral") == 1
assert all((D.labels(w)[t.MI == 0] == -1).all() for w in D.WALLS)
print("ok  labels: one row per patient, uncertain codes left out, no healthy patients in the wall heads")

for task in D.TASKS:
    y = D.labels(task)
    for half in ("pilot", "vault"):
        for f in range(D.N_FOLDS):
            tr, te = D.group(task, half, f, 0, D.ALL)
            assert not set(tr) & set(te) and (t.half.to_numpy()[np.r_[tr, te]] == half).all() and (y[np.r_[tr, te]] >= 0).all()
            if task in D.SMALL_TASKS:
                seen = set()
                for d in range(D.N_DRAWS):
                    g, te2 = D.group(task, half, f, d, 300)
                    assert len(g) == 300 and set(g) <= set(tr) and not set(g) & seen and np.array_equal(te, te2); seen |= set(g)
                    for n in D.SIZES:
                        s = D.group(task, half, f, d, n)[0]; assert np.array_equal(s, g[:n]) and abs(y[s].mean() - y[tr].mean()) < .03
print("ok  patients: nobody shared between training and test, between groups of a fold, or between pilot and vault")

X = D.matrix()[:200]; a = D.Scaler(X); other = X.copy() * 3 + 1; assert np.array_equal(a(X), D.Scaler(X)(X)) and np.abs(a(other)).max() <= 1
print("ok  scaling learns from the training patients only")

assert sorted(cnot_pairs(8, "brick")) == cnot_pairs(8, "chain")
rng = np.random.default_rng(0); C = circuit(8, 4, "brick"); th = rng.normal(size=C.n_ansatz); a = rng.normal(size=(1, 32))   # independent 256 x 256 matrices
def on(q, g): return np.kron(np.kron(np.eye(2 ** q), g), np.eye(2 ** (7 - q)))
def ry(x): return np.array([[np.cos(x / 2), -np.sin(x / 2)], [np.sin(x / 2), np.cos(x / 2)]])
def rz(x): return np.diag(np.exp([-.5j * x, .5j * x]))
P0, P1, NOT = np.diag([1, 0]), np.diag([0, 1]), np.array([[0, 1], [1, 0]]); s = np.eye(256)[0].astype(complex)
for l in range(4):
    for q in range(8): s = on(q, ry(a[0, 8 * l + q] + th[16 * l + q])) @ s
    for q in range(8): s = on(q, rz(th[16 * l + 8 + q])) @ s
    for c, u in cnot_pairs(8, "brick"): s = (on(c, P0) + on(c, P1) @ on(u, NOT)) @ s
for q in range(8): s = on(q, ry(th[64 + q])) @ s
assert np.allclose(s, C.forward(a, th)[0], atol=1e-12); print("ok  the brick-wall circuit equals an independent matrix calculation")

T = rng.normal(size=(6, 32)); y = np.array([0, 1, 0, 1, 1, 0])
for ent, ro in (("brick", "z+nn"), ("none", "z+nn"), ("ring", "z")):
    m = M.LeadVQC(ent, ro, use_fast=False); p = m.init(1); L, g = m.loss_grad(p, T, y, .01)
    for i in rng.choice(m.n_params, 25, replace=False):
        e = np.zeros_like(p); e[i] = 1e-5; assert abs((m.loss_grad(p + e, T, y, .01)[0] - m.loss_grad(p - e, T, y, .01)[0]) / 2e-5 - g[i]) < 1e-7
    if fast.AVAILABLE:
        L2, g2 = M.LeadVQC(ent, ro, use_fast=True).loss_grad(p, T, y, .01); assert abs(L - L2) < 1e-12 and np.abs(g - g2).max() < 1e-12
m = M.QuadModel(); p = m.init(1); g = m.loss_grad(p, T, y, .01)[1]
for i in range(66):
    e = np.zeros(66); e[i] = 1e-5; assert abs((m.loss_grad(p + e, T, y, .01)[0] - m.loss_grad(p - e, T, y, .01)[0]) / 2e-5 - g[i]) < 1e-7
print("ok  training gradients match numerical ones", "and the compiled version" if fast.AVAILABLE else "(numba not installed: slow version in use)")

z = rng.normal(size=(3, 32)); p = D.shuffled_leads(0, 0); back = D.reorder(D.reorder(z, p), np.argsort(p)); assert np.array_equal(back, z)
P, Q = M.q_states(z, M.SCALE, "none"), z.reshape(3, 4, 8) * M.SCALE                                   # without CNOTs the kernel has a known formula
d = Q.sum(1)[:, None] - Q.sum(1)[None]; assert np.allclose(np.abs(P @ P.conj().T) ** 2, np.prod(np.cos(d / 2) ** 2, axis=2)); print("ok  controls: lead shuffle is reversible, no-CNOT kernel equals its formula")
print("ALL OK")
