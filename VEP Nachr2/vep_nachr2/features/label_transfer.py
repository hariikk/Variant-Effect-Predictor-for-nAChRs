"""
In-fold neighbourhood label transfer (empirical target encoding).

For a query variant (gene g, position p) the encoder looks at TRAINING variants only and summarises their labels:
  * same-gene neighbours : other variants of gene g within +-R residues (weight exp(-d/tau))
  * paralog partners     : variants in the other 15 CHRN genes whose position aligns (Compara alignment)
                           to p within +-R residues (same weight kernel)
Each block gives smoothed class fractions (LOF, NNE, GOF) and log1p(total weight).

Leak control
  * Called per split with that split's training rows only (see nested_cross_validation(fold_feat=...)).
  * For training queries the row itself is excluded, and with ``groups`` also every row of the same
    paper group, so the training-side feature has the same "no sibling from my own study" property
    a test row has under paper-grouped CV.
"""
from __future__ import annotations

import numpy as np

from vep_nachr2.features.homolog_map import GENES, build_pos_maps


class LabelTransfer:
    def __init__(self, df, y, groups=None, radius: int = 3, tau: float = 1.5,
                 blocks=("same", "paralog"), alpha: float = 1.0):
        self.y = np.asarray(y)
        self.groups = None if groups is None else np.asarray(groups)
        self.alpha = alpha
        self.blocks = blocks
        n = len(df)
        gene = df["subunit"].astype(str).values
        pos = df["position"].astype(int).values
        pm = build_pos_maps()
        same = np.zeros((n, n), dtype=np.float32)
        par = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if gene[i] == gene[j]:
                    d = abs(pos[i] - pos[j])
                    if d <= radius:
                        same[i, j] = np.exp(-d / tau)
                else:
                    m = pm.get((gene[i], gene[j]))
                    if m is not None and 0 < pos[i] < len(m) and m[pos[i]] > 0:
                        d = abs(int(m[pos[i]]) - pos[j])
                        if d <= radius:
                            par[i, j] = np.exp(-d / tau)
        self.A = {"same": same, "paralog": par}
        self.Y1 = np.eye(3, dtype=np.float32)[self.y]
        self.n_features = 4 * len(blocks)

    def __call__(self, train_gidx, query_gidx, query_is_train: bool) -> np.ndarray:
        tr = np.asarray(train_gidx)
        q = np.asarray(query_gidx)
        prior = self.Y1[tr].mean(0)
        outs = []
        for b in self.blocks:
            S = self.A[b][np.ix_(q, tr)].copy()
            if query_is_train and self.groups is not None:
                S[self.groups[q][:, None] == self.groups[tr][None, :]] = 0.0
            cnt = S @ self.Y1[tr]                     # [nq, 3]
            tot = cnt.sum(1, keepdims=True)
            frac = (cnt + self.alpha * prior) / (tot + self.alpha)
            outs += [frac, np.log1p(tot)]
        return np.hstack(outs).astype(np.float64)
