"""Compiled version of the circuit's training step (numba). Same mathematics as circuit.py, several times faster.

If numba is not installed the pilot uses circuit.py instead. tests/test_pilot.py checks that both give the same numbers.
"""
from __future__ import annotations
import numpy as np
try:
    from numba import njit
    AVAILABLE = True
except Exception:                # not installed, or its DLL is blocked (Windows Application Control)
    AVAILABLE = False
    def njit(*a, **k):
        return lambda f: f


@njit(cache=True, fastmath=False)
def _ry(re, im, h, a):
    """Rotate the qubit whose basis bit has weight h by angle a, in place."""
    c, s = np.cos(a / 2), np.sin(a / 2)
    for b in range(0, len(re), 2 * h):
        for i in range(b, b + h):
            j = i + h; x, y = re[i], re[j]; re[i] = c * x - s * y; re[j] = s * x + c * y
            x, y = im[i], im[j]; im[i] = c * x - s * y; im[j] = s * x + c * y


@njit(cache=True)
def _dry(lr, li, pr, pi, h):
    g = 0.0
    for b in range(0, len(pr), 2 * h):
        for i in range(b, b + h):
            j = i + h; g += lr[j] * pr[i] + li[j] * pi[i] - lr[i] * pr[j] - li[i] * pi[j]
    return g


@njit(cache=True)
def _forward(ang, th, n, L, zs, perm, re, im, tr, ti):
    d = len(re); re[:] = 0; im[:] = 0; re[0] = 1
    for l in range(L):
        o = 2 * n * l
        for q in range(n):
            _ry(re, im, 1 << (n - 1 - q), ang[l * n + q] + th[o + q])
        for i in range(d):
            f = 0.0
            for q in range(n):
                f += th[o + n + q] * zs[q, i]
            c, s = np.cos(f / 2), -np.sin(f / 2); tr[i] = re[i] * c - im[i] * s; ti[i] = re[i] * s + im[i] * c
        for i in range(d):
            re[i] = tr[perm[i]]; im[i] = ti[perm[i]]
    for q in range(n):
        _ry(re, im, 1 << (n - 1 - q), th[2 * n * L + q])


@njit(cache=True)
def expectations(A, th, n, L, zs, perm, signs):
    d = zs.shape[1]; out = np.zeros((len(A), len(signs))); re, im, tr, ti = np.zeros(d), np.zeros(d), np.zeros(d), np.zeros(d)
    for k in range(len(A)):
        _forward(A[k], th, n, L, zs, perm, re, im, tr, ti)
        for o in range(len(signs)):
            v = 0.0
            for i in range(d):
                v += signs[o, i] * (re[i] * re[i] + im[i] * im[i])
            out[k, o] = v
    return out


@njit(cache=True)
def step(A, th, w, b, y, sw, n, L, zs, perm, inv, signs):
    """Scores, readout gradient and circuit gradient of the weighted cross-entropy (adjoint method)."""
    d = zs.shape[1]; N = len(A); g = np.zeros(len(th)); gw = np.zeros(len(w)); f = np.zeros(N); gb = 0.0; fb = 2 * n * L
    pr, pi, lr, li, tr, ti = np.zeros(d), np.zeros(d), np.zeros(d), np.zeros(d), np.zeros(d), np.zeros(d); ob = np.zeros(d); z = np.zeros(len(w))
    for i in range(d):
        for o in range(len(w)):
            ob[i] += w[o] * signs[o, i]
    for k in range(N):
        _forward(A[k], th, n, L, zs, perm, pr, pi, tr, ti)
        s = b
        for o in range(len(w)):
            v = 0.0
            for i in range(d):
                v += signs[o, i] * (pr[i] * pr[i] + pi[i] * pi[i])
            z[o] = v; s += w[o] * v
        f[k] = s; r = sw[k] * (1 / (1 + np.exp(-s)) - y[k]) / N; gb += r
        for o in range(len(w)):
            gw[o] += r * z[o]
        for i in range(d):
            lr[i] = r * ob[i] * pr[i]; li[i] = r * ob[i] * pi[i]
        for q in range(n):
            g[fb + q] += _dry(lr, li, pr, pi, 1 << (n - 1 - q))
        for q in range(n):
            h = 1 << (n - 1 - q); _ry(pr, pi, h, -th[fb + q]); _ry(lr, li, h, -th[fb + q])
        for l in range(L - 1, -1, -1):
            o = 2 * n * l
            for i in range(d):
                tr[i] = pr[inv[i]]; ti[i] = pi[inv[i]]
            pr[:] = tr; pi[:] = ti
            for i in range(d):
                tr[i] = lr[inv[i]]; ti[i] = li[inv[i]]
            lr[:] = tr; li[:] = ti
            for i in range(d):
                m = lr[i] * pi[i] - li[i] * pr[i]; ph = 0.0
                for q in range(n):
                    g[o + n + q] += m * zs[q, i]; ph += th[o + n + q] * zs[q, i]
                c, s = np.cos(ph / 2), np.sin(ph / 2)
                x, u = pr[i], pi[i]; pr[i] = x * c - u * s; pi[i] = x * s + u * c
                x, u = lr[i], li[i]; lr[i] = x * c - u * s; li[i] = x * s + u * c
            for q in range(n):
                g[o + q] += _dry(lr, li, pr, pi, 1 << (n - 1 - q))
            for q in range(n):
                h = 1 << (n - 1 - q); a = -(A[k, l * n + q] + th[o + q]); _ry(pr, pi, h, a); _ry(lr, li, h, a)
    return f, g, gw, gb
