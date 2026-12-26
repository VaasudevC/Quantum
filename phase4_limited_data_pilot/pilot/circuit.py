"""The quantum circuit: n qubits, L layers, exact statevector simulation with adjoint (exact) gradients.

One layer (repeated L times):
    1. Encoding + trainable offset:  Ry(angle_i + theta_ry[l, i]) on every qubit i
    2. Trainable rotation:           Rz(theta_rz[l, i])           on every qubit i
    3. Entangling block:             CNOT gates between qubits (pattern below)
Final:                               Ry(theta_final[i]) on every qubit, then measure <Z_i>.
Trainable circuit parameters: 2*n*L + n.

Entangling patterns (`entangler=`):
    "ring"  CNOT 0->1, 1->2, ..., (n-1)->0     <- the poster circuit (default)
    "chain" CNOT 0->1, ..., (n-2)->(n-1)        (ring without the wrap-around gate)
    "all"   CNOT i->j for every pair i < j      (all-to-all)
    "brick" CNOT 0->1, 2->3, 4->5, 6->7, then 1->2, 3->4, 5->6   (brick-wall: 7 neighbour links in only 2 time steps)
    "none"  no CNOTs: every qubit evolves on its own, the state is never entangled

Pilot additions: the "brick" pattern and the "z+nn" readout. Everything else is the poster-studies circuit.

That file is cloud_repo/ieee/qsim.py with ONE change: the CNOT block is built from a list of (control, target) pairs instead
of being hard-wired to the ring. For entangler="ring" it builds exactly the same permutation, so results are bit-identical
to the campaign (checked in poster_pipeline_studies).
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np


def cnot_pairs(n: int, entangler: str):
    if entangler == "ring":
        return [(i, (i + 1) % n) for i in range(n)] if n > 1 else []
    if entangler == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if entangler == "brick":
        return [(i, i + 1) for i in range(0, n - 1, 2)] + [(i, i + 1) for i in range(1, n - 1, 2)]
    if entangler == "all":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if entangler == "none":
        return []
    raise ValueError(entangler)


class Circuit:
    def __init__(self, n: int, layers: int, entangler: str = "ring"):
        self.n, self.L, self.entangler = n, layers, entangler
        self.dim = 1 << n
        self.n_ansatz = 2 * n * layers + n
        self.n_slots = n * layers
        self.pairs = cnot_pairs(n, entangler)
        idx = np.arange(self.dim)
        bits = np.stack([(idx >> (n - 1 - j)) & 1 for j in range(n)])
        self.zsign = (1 - 2 * bits).astype(np.float64)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        zz = np.stack([self.zsign[i] * self.zsign[j] for i, j in pairs]) if pairs else np.zeros((0, self.dim))
        nn = np.stack([self.zsign[i] * self.zsign[i + 1] for i in range(n - 1)])   # neighbouring pairs only
        self.signs = {"z": self.zsign, "zz": np.vstack([self.zsign, zz]), "z+nn": np.vstack([self.zsign, nn])}
        # every CNOT permutes basis states; compose the block's CNOTs in order (same construction as ieee/qsim.py)
        perm = idx.copy()
        for c, t in self.pairs:
            cb, tb = 1 << (n - 1 - c), 1 << (n - 1 - t)
            perm = perm[np.where((idx & cb) != 0, idx ^ tb, idx)]
        self.ring = perm
        self.ring_inv = np.empty(self.dim, dtype=np.int64); self.ring_inv[perm] = idx

    # ---- gates (unchanged from ieee/qsim.py) ----------------------------------------------------------------------
    def ry(self, state, q, angles):
        if not state.flags.c_contiguous:
            state = np.ascontiguousarray(state)
        B = state.shape[0]; L = 1 << q; R = 1 << (self.n - 1 - q)
        c = np.cos(angles / 2); s = np.sin(angles / 2)
        out = np.empty_like(state)
        if 2 * R >= 32:
            v = state.view(np.float64).reshape(B, L, 2, 2 * R); o = out.view(np.float64).reshape(B, L, 2, 2 * R)
            c = c[:, None, None]; s = s[:, None, None]; tmp = np.empty((B, L, 2 * R))
        else:
            v = state.reshape(B, L, 2, R); o = out.reshape(B, L, 2, R)
            c = c[:, None, None]; s = s[:, None, None]; tmp = np.empty((B, L, R), dtype=state.dtype)
        s0, s1, o0, o1 = v[:, :, 0], v[:, :, 1], o[:, :, 0], o[:, :, 1]
        np.multiply(c, s0, out=o0); np.multiply(s, s1, out=tmp); np.subtract(o0, tmp, out=o0)
        np.multiply(s, s0, out=o1); np.multiply(c, s1, out=tmp); np.add(o1, tmp, out=o1)
        return out

    def _ry_grad(self, lam, psi, q):
        B = psi.shape[0]; sh = (B, 1 << q, 2, 1 << (self.n - 1 - q))
        p = psi.reshape(sh); l = lam.reshape(sh)
        return float(np.real(np.vdot(l[:, :, 1, :], p[:, :, 0, :]) - np.vdot(l[:, :, 0, :], p[:, :, 1, :])))

    def _rz_phase(self, phis):
        return np.exp(-0.5j * (phis @ self.zsign))

    def forward(self, angles, theta):
        n = self.n; B = angles.shape[0]; S = 2 * n
        psi = np.zeros((B, self.dim), dtype=np.complex128); psi[:, 0] = 1.0
        for L in range(self.L):
            base = S * L
            a = angles[:, L * n:(L + 1) * n] + theta[base:base + n][None, :]
            for i in range(n):
                psi = self.ry(psi, i, a[:, i])
            psi *= self._rz_phase(theta[base + n: base + 2 * n])[None, :]
            psi = np.take(psi, self.ring, axis=1)
        fb = S * self.L
        for i in range(n):
            psi = self.ry(psi, i, np.full(B, theta[fb + i]))
        return psi

    def expectations(self, psi, readout="z"):
        probs = psi.real ** 2 + psi.imag ** 2
        return probs @ self.signs[readout].T

    def backward(self, psi, g, angles, theta, readout="z"):
        n = self.n; S = 2 * n
        lam = (g @ self.signs[readout]) * psi
        psi = psi.copy(); grad = np.zeros(self.n_ansatz)
        fb = S * self.L
        B = psi.shape[0]
        for i in range(n):
            grad[fb + i] = self._ry_grad(lam, psi, i)
        for i in range(n):
            a = np.full(B, -theta[fb + i]); psi = self.ry(psi, i, a); lam = self.ry(lam, i, a)
        for L in reversed(range(self.L)):
            base = S * L
            psi = psi[:, self.ring_inv]; lam = lam[:, self.ring_inv]
            M = (np.conj(lam) * psi) @ self.zsign.T
            grad[base + n: base + 2 * n] = M.imag.sum(axis=0)
            ph = np.conj(self._rz_phase(theta[base + n: base + 2 * n]))[None, :]
            psi = psi * ph; lam = lam * ph
            for i in range(n):
                grad[base + i] = self._ry_grad(lam, psi, i)
            a_all = angles[:, L * n:(L + 1) * n] + theta[base:base + n][None, :]
            for i in range(n):
                psi = self.ry(psi, i, -a_all[:, i]); lam = self.ry(lam, i, -a_all[:, i])
        return grad


@lru_cache(maxsize=None)
def circuit(n: int = 8, layers: int = 4, entangler: str = "ring") -> Circuit:
    return Circuit(n, layers, entangler)
