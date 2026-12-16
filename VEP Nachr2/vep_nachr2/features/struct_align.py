"""Minimal TM-align-style structural alignment of two protein chains (C-alpha only).

Written because biotite 0.40 has no ``superimpose_structural_homologs``.  Algorithm (Zhang & Skolnick 2005, simplified):
  1. seed alignment from a BLOSUM62 global alignment of the two residue sequences
  2. superimpose the aligned C-alpha pairs (Kabsch) with iterative outlier rejection
  3. build S[i, j] = 1 / (1 + (d_ij / d0)^2) on the superposed coordinates and re-align by Needleman-Wunsch on S
  4. repeat 2-3 until the alignment stops changing; keep the alignment with the best TM-score.
"""
from __future__ import annotations
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

_B62 = substitution_matrices.load("BLOSUM62")


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation R and translation t minimising |R P + t - Q| (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def _seed(seqA: str, seqB: str):
    al = PairwiseAligner()
    al.substitution_matrix = _B62
    al.open_gap_score, al.extend_gap_score, al.mode = -11, -1, "global"
    a = al.align(seqA, seqB)[0]
    pairs = []
    for (s1, e1), (s2, e2) in zip(*a.aligned):
        pairs += [(s1 + k, s2 + k) for k in range(e1 - s1)]
    return pairs


def _nw(S: np.ndarray, gap: float = -0.6):
    """Needleman-Wunsch maximising sum(S) with a linear gap penalty; returns aligned (i, j) pairs."""
    n, m = S.shape
    F = np.zeros((n + 1, m + 1))
    F[:, 0] = gap * np.arange(n + 1)
    F[0, :] = gap * np.arange(m + 1)
    T = np.zeros((n + 1, m + 1), dtype=np.int8)
    T[1:, 0], T[0, 1:] = 1, 2
    for i in range(1, n + 1):
        diag = F[i - 1, :-1] + S[i - 1]
        up = F[i - 1, 1:] + gap
        for j in range(1, m + 1):
            a, b, c = diag[j - 1], up[j - 1], F[i, j - 1] + gap
            if a >= b and a >= c:
                F[i, j], T[i, j] = a, 0
            elif b >= c:
                F[i, j], T[i, j] = b, 1
            else:
                F[i, j], T[i, j] = c, 2
    i, j, out = n, m, []
    while i > 0 and j > 0:
        t = T[i, j]
        if t == 0:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _fit(A, B, pairs, d_cut=5.0, n_iter=6):
    idx = np.array(pairs)
    keep = np.arange(len(idx))
    R = np.eye(3); t = np.zeros(3)
    for _ in range(n_iter):
        if len(keep) < 4:
            break
        R, t = kabsch(A[idx[keep, 0]], B[idx[keep, 1]])
        d = np.linalg.norm((A[idx[:, 0]] @ R.T + t) - B[idx[:, 1]], axis=1)
        new = np.where(d < d_cut)[0]
        if len(new) < 4 or np.array_equal(new, keep):
            break
        keep = new
    return R, t


def tm_score(A, B, pairs, R, t, L):
    d0 = max(1.24 * (L - 15) ** (1 / 3) - 1.8, 0.5)
    idx = np.array(pairs)
    d = np.linalg.norm((A[idx[:, 0]] @ R.T + t) - B[idx[:, 1]], axis=1)
    return float(np.sum(1 / (1 + (d / d0) ** 2)) / L)


def structural_align(A: np.ndarray, seqA: str, B: np.ndarray, seqB: str, max_iter: int = 30):
    """Align chain A onto chain B.  Returns (pairs, R, t, tm, dists) with pairs = [(iA, iB), ...]."""
    L = len(B)
    d0 = max(1.24 * (L - 15) ** (1 / 3) - 1.8, 0.5)
    best = None
    for gap in (-0.6, -0.3, -1.0):
        pairs = _seed(seqA, seqB)
        prev = None
        for _ in range(max_iter):
            R, t = _fit(A, B, pairs)
            Ap = A @ R.T + t
            d = np.linalg.norm(Ap[:, None, :] - B[None, :, :], axis=2)
            S = 1 / (1 + (d / d0) ** 2)
            pairs = _nw(S, gap)
            key = tuple(pairs)
            if key == prev:
                break
            prev = key
        R, t = _fit(A, B, pairs)
        tm = tm_score(A, B, pairs, R, t, L)
        if best is None or tm > best[3]:
            idx = np.array(pairs)
            dist = np.linalg.norm((A[idx[:, 0]] @ R.T + t) - B[idx[:, 1]], axis=1)
            best = (pairs, R, t, tm, dist)
    return best
