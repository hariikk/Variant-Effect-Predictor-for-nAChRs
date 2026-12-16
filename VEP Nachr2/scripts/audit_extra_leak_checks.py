"""Audit: (1) bootstrap-over-rows CI of the headline macro-F1 (seed-to-seed spread understates real uncertainty because seeds re-shuffle the SAME 943 rows),
(2) position-grouped CV (all substitutions at a residue stay together, any species), (3) neighbourhood-grouped CV (gene + 11-residue bin), same final ET + both neighbour blocks.
python -X utf8 scripts/audit_extra_leak_checks.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
def feats(tri, tei, enc):
    if not enc: return X[tri], X[tei]
    return (np.hstack([X[tri], neighbour_encoding(tri, tri, gene, pos, y, loo=True), spatial_encoding(tri, tri, D3, pos, y, loo=True)]),
            np.hstack([X[tei], neighbour_encoding(tei, tri, gene, pos, y, loo=False), spatial_encoding(tei, tri, D3, pos, y, loo=False)]))
def run(s, mode, enc):
    yp = np.zeros(len(y), int)
    if mode == "random": spl = StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y)
    else:
        g = (pd.factorize(pd.Series(gene) + "|" + pd.Series(pos.astype(int).astype(str)))[0] if mode == "position" else pd.factorize(pd.Series(gene) + "|" + pd.Series((pos // 11).astype(int).astype(str)))[0])
        spl = StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y, g)
    for tr, te in spl:
        A, B = feats(tr, te, enc)
        yp[te] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return yp
import pandas as pd
nj = int(sys.argv[1]); out = {}; rng = np.random.default_rng(0)
for mode in ("random", "position", "neighbourhood"):
    for enc in (False, True):
        P = Parallel(n_jobs=nj)(delayed(run)(s, mode, enc) for s in range(10)); P = np.array(P)
        per = [f1_score(y, p, average="macro") for p in P]; micro = [f1_score(y, p, average="micro") for p in P]
        boots = []
        for _ in range(500):
            ix = rng.integers(0, len(y), len(y)); boots.append(np.mean([f1_score(y[ix], p[ix], average="macro") for p in P[:3]]))
        lo, hi = np.percentile(boots, [2.5, 97.5]); out[f"{mode}|{'enc' if enc else 'base'}"] = {"macro_mean": float(np.mean(per)), "seed_sd": float(np.std(per)), "micro": float(np.mean(micro)), "boot95": [float(lo), float(hi)]}
        print(f"{mode:14s} {'+enc' if enc else 'base':5s} macro {np.mean(per):.4f} (seed SD {np.std(per):.4f}; row-bootstrap 95% CI {lo:.3f}-{hi:.3f})  micro {np.mean(micro):.4f}", flush=True)
json.dump(out, open(RESULTS_DIR / "audit_extra_leak_checks.json", "w"), indent=1)
