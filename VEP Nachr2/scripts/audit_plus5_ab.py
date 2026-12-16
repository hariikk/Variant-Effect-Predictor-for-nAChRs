"""plus4 vs plus5 headline CV (final ET + both neighbour blocks, 10 seeds). Original audit_plus4_ab docstring: (1) headline CV on the v4 table (conflicts removed, bogus PMIDs cleaned, hunt rows added) vs the v3 table, same final ET + both neighbour blocks, 10 seeds;
(2) PROSPECTIVE test: the hunt rows were found after all model selection, so train on the other rows and predict them (no selection bias; n is small).
python -X utf8 scripts/audit_plus4_ab.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
def load(ver):
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{ver}/final_mapped.xlsx")); df = df.reset_index(drop=True)
    X = np.load(RESULTS_DIR / f"{ver}_X.npz")["X"]; assert len(X) == len(df), (ver, len(X), len(df))
    return df, X, df.effect.map(LAB).values, np.load(RESULTS_DIR / f"d3_{ver}.npy")
def build(X, D3, gene, pos, y, tr, te):
    A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
    B = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]); return A, B
def cv(ver, s):
    df, X, y, D3 = load(ver); gene = df.subunit.values; pos = df.position.values.astype(float); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        A, B = build(X, D3, gene, pos, y, tr, te); yp[te] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return sc(y, yp)
nj = int(sys.argv[1]); out = {}
for ver in ("plus4", "plus5"):
    r = np.array(Parallel(n_jobs=nj)(delayed(cv)(ver, s) for s in range(10))); out[ver] = r.tolist()
    print(f"{ver}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} F1 LOF/NNE/GOF {r[:,2].mean():.3f}/{r[:,3].mean():.3f}/{r[:,4].mean():.3f}  (n rows = {len(load(ver)[0])})", flush=True)

import json; json.dump(out, open(RESULTS_DIR / "audit_plus5_ab.json", "w"))
