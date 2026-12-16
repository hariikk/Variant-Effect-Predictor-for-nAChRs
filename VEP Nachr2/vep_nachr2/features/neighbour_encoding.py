"""In-fold positional neighbour encoding (Run 54).

For every query variant, summarise the labels of the TRAINING variants that lie close to it in the same subunit:
  * smoothed class fractions (LOF / no-net-effect / GOF) among training variants within +-``radius`` residues
    (additive smoothing towards the training class prior with weight ``alpha``),
  * log(1 + number of such variants),
  * distance (in residues, capped at ``max_dist``) to the nearest training variant of each class.
Seven columns in total.

Leakage rules (tested in tests/test_neighbour_encoding.py):
  * labels are read ONLY from ``train_idx``; a test row's own label and other test labels are never used;
  * when ``loo=True`` (query rows that are themselves training rows) a row never counts itself.
"""
from __future__ import annotations
import numpy as np


def neighbour_encoding(query_idx, train_idx, gene, position, y, *, loo: bool, radius: int = 5, alpha: float = 3.0, max_dist: float = 50.0, n_classes: int = 3) -> np.ndarray:
    qi, ti = np.asarray(query_idx), np.asarray(train_idx)
    gene, position, y = np.asarray(gene), np.asarray(position, dtype=float), np.asarray(y)
    yt = y[ti]
    prior = np.bincount(yt, minlength=n_classes) / len(ti)
    onehot = np.stack([(yt == c) for c in range(n_classes)], 0)
    same = gene[qi][:, None] == gene[ti][None, :]
    if loo:
        same = same & (qi[:, None] != ti[None, :])
    dist = np.abs(position[qi][:, None] - position[ti][None, :])
    near = same & (dist <= radius)
    cnt = np.stack([(near & onehot[c][None, :]).sum(1) for c in range(n_classes)], 1).astype(float)
    n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(n_classes):
        out.append(np.minimum(np.where(same & onehot[c][None, :], dist, np.inf).min(1), max_dist)[:, None])
    return np.hstack(out)


def add_neighbour_encoding(X, train_idx, test_idx, gene, position, y, **kw):
    """Return (X_train_aug, X_test_aug): the base features plus the 7 in-fold encoding columns."""
    Xtr = np.hstack([X[train_idx], neighbour_encoding(train_idx, train_idx, gene, position, y, loo=True, **kw)])
    Xte = np.hstack([X[test_idx], neighbour_encoding(test_idx, train_idx, gene, position, y, loo=False, **kw)])
    return Xtr, Xte
