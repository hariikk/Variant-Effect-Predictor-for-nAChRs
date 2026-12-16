"""Audit: how much do the flagged row classes (datacheck/output/v3_row_flags.xlsx) move the headline model?  Final ET (leaf 2) + sequence & 3-D neighbour blocks, standard 5-fold CV, v3 table, seeds 0-9.
Test set = rows with NO flag in every arm (so arms are comparable); the arms differ only in which flagged rows are allowed in TRAINING (incl. the neighbour-label encoders).
python -I -X utf8 scripts/audit_flag_impact.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
fl = pd.read_pickle("C:/Users/harik/AppData/Local/Temp/claude/s/555987110140/scratchpad/flags.pkl")["flags"].values
has = lambda tag: np.array([tag in f for f in fl])
clean = np.array([f == "" for f in fl])
ARMS = {"all rows in training": np.zeros(len(y), bool), "drop F3 ligand-pharmacology": has("F3"), "drop F1/F2 bogus PMID": has("F1") | has("F2"), "drop F5/F6 guessed mapping": has("F5") | has("F6"),
        "drop F4 chimera/AChBP/crystal": has("F4"), "drop F7 phospho + F8 clinical": has("F7") | has("F8"), "drop ALL flagged": ~clean}
def seed_run(s, drop):
    yp = np.full(len(y), -1)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        tri = tr[~drop[tr]]; tei = te[clean[te]]
        A = np.hstack([X[tri], neighbour_encoding(tri, tri, gene, pos, y, loo=True), spatial_encoding(tri, tri, D3, pos, y, loo=True)])
        B = np.hstack([X[tei], neighbour_encoding(tei, tri, gene, pos, y, loo=False), spatial_encoding(tei, tri, D3, pos, y, loo=False)])
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tri]); yp[tei] = m.predict(B)
    k = clean; return sc(y[k], yp[k])
nj = int(sys.argv[1]); res = {}
print("clean test rows:", int(clean.sum()), "of", len(y))
for name, drop in ARMS.items():
    res[name] = Parallel(n_jobs=nj)(delayed(seed_run)(s, drop) for s in range(10)); r = np.array(res[name])
    print(f"{name:34s} train n~{int((~drop).sum()):4d}  macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}  F1 LOF/NNE/GOF {r[:,2].mean():.3f}/{r[:,3].mean():.3f}/{r[:,4].mean():.3f}", end="")
    if name != "all rows in training": print(f"   d {r[:,0].mean()-np.array(res['all rows in training'])[:,0].mean():+.4f} p {paired_greater(r[:,0], np.array(res['all rows in training'])[:,0])[1]:.3f}")
    else: print(flush=True)
json.dump(res, open(RESULTS_DIR / "audit_flag_impact.json", "w"))
