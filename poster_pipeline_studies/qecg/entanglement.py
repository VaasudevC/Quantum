"""Measuring entanglement in the circuit's output states.

For each ECG the circuit produces a state of n qubits. We ask how entangled that state is:

* Single-qubit purity  Tr(rho_i^2): 1 if qubit i is on its own (not entangled), 0.5 if it is maximally entangled.
* Meyer-Wallach Q = 2 * (1 - mean_i Tr(rho_i^2)):  0 = product state (no entanglement), 1 = maximal. A standard
  whole-state measure used in quantum machine learning papers.
* Pairwise quantum mutual information I(i:j) = S(rho_i) + S(rho_j) - S(rho_ij): how strongly two qubits are correlated
  (classical + quantum). The "connection map" of the trained circuit.
* Pairwise concurrence C(i, j) (Wootters): entanglement between exactly the two qubits i and j after ignoring the rest.
  Often 0 even when the whole state is highly entangled (entanglement can be spread over many qubits).

All are computed exactly from the simulated statevector (no sampling).
"""
from __future__ import annotations
import numpy as np


def _rdm(psi, keep, n):
    """Reduced density matrix of qubits `keep` (list, in order) for a single n-qubit state vector psi."""
    t = psi.reshape([2] * n)
    rest = [q for q in range(n) if q not in keep]
    t = np.transpose(t, list(keep) + rest).reshape(2 ** len(keep), -1)
    return t @ t.conj().T


def _entropy(rho):
    ev = np.clip(np.linalg.eigvalsh(rho).real, 0, 1)
    ev = ev[ev > 1e-12]
    return float(-(ev * np.log2(ev)).sum())


_YY = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, -1j], [1j, 0]]))


def concurrence(rho):
    R = rho @ _YY @ rho.conj() @ _YY
    lam = np.sqrt(np.clip(np.sort(np.linalg.eigvals(R).real)[::-1], 0, None))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def measures(psis, n):
    """psis: (B, 2^n) states. Returns dict with per-sample Meyer-Wallach Q and the mean pairwise maps (n x n)."""
    B = len(psis)
    Q = np.zeros(B); MI = np.zeros((n, n)); CON = np.zeros((n, n)); pur = np.zeros((B, n))
    for b, psi in enumerate(psis):
        rhos = [_rdm(psi, [i], n) for i in range(n)]
        S1 = [_entropy(r) for r in rhos]
        pur[b] = [float(np.real(np.trace(r @ r))) for r in rhos]
        Q[b] = 2 * (1 - pur[b].mean())
        for i in range(n):
            for j in range(i + 1, n):
                r2 = _rdm(psi, [i, j], n)
                MI[i, j] += S1[i] + S1[j] - _entropy(r2)
                CON[i, j] += concurrence(r2)
    MI = (MI + MI.T) / B; CON = (CON + CON.T) / B
    return dict(meyer_wallach=Q, mutual_info=MI, concurrence=CON, purity=pur)
