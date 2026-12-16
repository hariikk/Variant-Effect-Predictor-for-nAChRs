"""Shared helpers for experiments on the plus table (910 rows) under STANDARD 5-fold CV."""
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.stats import paired_greater
from vep_nachr2.features.homolog_map import build_pos_maps
from vep_nachr2.data.reference import load_reference_sequence
LAB = {"LOF": 0, "No net effect": 1, "GOF": 2}
def load_plus(version="plus"):
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{version}/final_mapped.xlsx")); df = df.reset_index(drop=True)
    X = np.load(RESULTS_DIR / f"{version}_X.npz")["X"]; assert len(X) == len(df)
    is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values
    return df, X, df.effect.map(LAB).values, is_new
def universal_pos(df):
    pm = build_pos_maps(); U = {}
    for g in sorted(set(df.subunit)):
        n = len(load_reference_sequence(g)); u = np.full(n + 1, np.nan)
        if g == "CHRNA7": u[1:] = np.arange(1, n + 1)
        else:
            m = pm[(g, "CHRNA7")]; u[m > 0] = m[m > 0]
            idx = np.where(~np.isnan(u))[0]; u[1:] = np.interp(np.arange(1, n + 1), idx, u[idx]) if len(idx) > 1 else np.arange(1, n + 1)
        U[g] = u
    return np.array([U[g][int(p)] for g, p in zip(df.subunit, df.position)])
MODELS = {"ET": lambda s, nj=1: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=nj, random_state=s),
          "RF": lambda s, nj=1: RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=nj, random_state=s),
          "CB": lambda s, nj=1: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=nj)}
def sc(yt, yp): return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)]
def cv_seed(mn, X, y, s, aug=None, fold_fn=None, weights=None, idx=None):
    """One seed of 5-fold CV. fold_fn(tr, te) -> (Xtr, Xte) lets a method add in-fold features. aug=(Xa, ya[, wa]) training-only rows. weights = per-row sample weights over all rows."""
    idx = np.arange(len(y)) if idx is None else idx
    yp = np.zeros(len(idx), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tri, tei = idx[tr], idx[te]
        Xtr, Xte = (fold_fn(tri, tei) if fold_fn else (X[tri], X[tei])); ytr = y[tri]; w = None if weights is None else weights[tri]
        if aug is not None:
            Xtr = np.vstack([Xtr, aug[0]]); ytr = np.r_[ytr, aug[1]]
            if w is not None or len(aug) > 2: w = np.r_[np.ones(len(tri)) if w is None else w, aug[2] if len(aug) > 2 else np.ones(len(aug[1]))]
        m = MODELS[mn](s)
        m.fit(Xtr, ytr, **({"sample_weight": w} if w is not None else {}))
        yp[te] = np.asarray(m.predict(Xte)).ravel()
    return sc(y[idx], yp)
def compare(name, base, arm):
    b, a = np.array(base), np.array(arm); d = a[:, 0].mean() - b[:, 0].mean(); p = paired_greater(a[:, 0], b[:, 0])[1]
    return f"{name}: macro {a[:,0].mean():.4f} micro {a[:,1].mean():.4f} | d {d:+.4f} p {p:.3f} | F1 LOF/NNE/GOF {a[:,2].mean():.3f}/{a[:,3].mean():.3f}/{a[:,4].mean():.3f}"
