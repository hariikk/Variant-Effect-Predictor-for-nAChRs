"""In-fold NON-LOCAL 3D neighbour encoding (Run 66).

Companion to ``neighbour_encoding`` (sequence window). For each query variant, summarise the labels of TRAINING variants of the same subunit that are close in
3-D space (C-beta distance, C-alpha for glycine, in the subunit's own PDB / AlphaFold chain) but NOT close in sequence (|position difference| > ``min_seq_sep``);
the sequence-local neighbours are already covered by the sequence-window block. Seven columns, same layout as the sequence block:
smoothed class fractions among training variants within ``radius`` angstrom, log(1 + count), distance (angstrom, capped) to the nearest training variant of each class.
Variants whose residue has no coordinate (not resolved in the structure) get no neighbours (prior fractions, count 0, capped distances).

Leakage rules (tests/test_spatial_encoding.py): labels are read only from ``train_idx``; with ``loo=True`` a row never counts itself; distances come from structures only.
"""
from __future__ import annotations
import warnings
import numpy as np


def structure_distance_matrix(gene, position) -> np.ndarray:
    """NxN within-subunit C-beta distance matrix (angstrom) for (gene, position) pairs; NaN across genes or when a residue is unmapped."""
    from vep_nachr2.config import PDB_MAPPING
    from vep_nachr2.data.reference import load_reference_sequence
    from vep_nachr2.features import structural as S
    gene, position = np.asarray(gene), np.asarray(position)
    D = np.full((len(gene), len(gene)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in sorted(set(gene)):
            info = PDB_MAPPING[g]
            res = S._load_pdb_resources(info["pdb_id"])
            if res is None:
                continue
            chain = res["structure"][0][info["chain"]]
            amap = S._build_alignment_map(load_reference_sequence(g), chain, info["chain"])
            idx, pts = [], []
            for i in np.where(gene == g)[0]:
                rid = amap.get(int(position[i]))
                if rid is None or rid not in chain:
                    continue
                r = chain[rid]
                a = r["CB"] if "CB" in r else (r["CA"] if "CA" in r else None)
                if a is not None:
                    idx.append(i); pts.append(a.coord)
            if idx:
                C = np.stack(pts)
                D[np.ix_(idx, idx)] = np.linalg.norm(C[:, None] - C[None], axis=2)
    return D


def spatial_encoding(query_idx, train_idx, dist, position, y, *, loo: bool, radius: float = 10.0, min_seq_sep: float = 5.0, alpha: float = 3.0, max_dist: float = 30.0, n_classes: int = 3) -> np.ndarray:
    qi, ti = np.asarray(query_idx), np.asarray(train_idx)
    position, y = np.asarray(position, dtype=float), np.asarray(y)
    yt = y[ti]
    prior = np.bincount(yt, minlength=n_classes) / len(ti)
    onehot = np.stack([(yt == c) for c in range(n_classes)], 0)
    d = np.asarray(dist)[np.ix_(qi, ti)]
    ok = np.isfinite(d) & (np.abs(position[qi][:, None] - position[ti][None, :]) > min_seq_sep)
    if loo:
        ok &= qi[:, None] != ti[None, :]
    near = ok & (d <= radius)
    cnt = np.stack([(near & onehot[c][None, :]).sum(1) for c in range(n_classes)], 1).astype(float)
    n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(n_classes):
        out.append(np.minimum(np.where(ok & onehot[c][None, :], d, np.inf).min(1), max_dist)[:, None])
    return np.hstack(out)
