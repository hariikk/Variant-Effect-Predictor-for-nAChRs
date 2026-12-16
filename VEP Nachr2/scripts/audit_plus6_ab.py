"""plus6 = plus5 + 101 rows (alpha7 G152K / alpha4 K158G + the 99 supplementary Ala-scan rows of PMID 35679899). The M4 Ala-scan cluster (F10, ~125 rows, 96 % NNE) dominates the class balance,
so report the headline three ways (final ET + both neighbour blocks, standard 5-fold, seeds 0-9):
  headline          train all, test all                    (what you get from the table as it is)
  test w/o F10      train all, test only the non-F10 rows  (do the cluster rows help the other rows?)
  plus5-like        train w/o F10, test only non-F10 rows  (same test rows as above; the cluster is not available)
python -X utf8 scripts/audit_plus6_ab.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
VER = "plus6"
df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{VER}/final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(RESULTS_DIR / f"{VER}_X.npz")["X"]; D3 = np.load(RESULTS_DIR / f"d3_{VER}.npy"); assert len(X) == len(df)
y = df.effect.map(LAB).values; gene = df.subunit.values; pos = df.position.values.astype(float)
fb = pd.read_csv(ROOT.parent / f"datacheck/output/{VER}_flag_by_row.csv"); assert len(fb) == len(df)
f10 = np.array(["F10" in f for f in fb["flags"].fillna("").values])
def seed_run(s, drop, test_mask):
    yp = np.full(len(y), -1)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        tri = tr[~drop[tr]]; tei = te[test_mask[te]]
        A = np.hstack([X[tri], neighbour_encoding(tri, tri, gene, pos, y, loo=True), spatial_encoding(tri, tri, D3, pos, y, loo=True)])
        B = np.hstack([X[tei], neighbour_encoding(tei, tri, gene, pos, y, loo=False), spatial_encoding(tei, tri, D3, pos, y, loo=False)])
        yp[tei] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tri]).predict(B)
    return sc(y[test_mask], yp[test_mask])
ARMS = {"headline (train all, test all)": (np.zeros(len(y), bool), np.ones(len(y), bool)), "train all, test non-F10 rows": (np.zeros(len(y), bool), ~f10), "train w/o F10, test non-F10 rows": (f10, ~f10)}
nj = int(sys.argv[1]); res = {}
print(f"{VER}: {len(y)} rows, F10 rows {int(f10.sum())} ({np.bincount(y[f10], minlength=3).tolist()} LOF/NNE/GOF), class shares all {np.round(np.bincount(y)/len(y),3).tolist()}, non-F10 {np.round(np.bincount(y[~f10])/(~f10).sum(),3).tolist()}", flush=True)
for name, (drop, tm) in ARMS.items():
    res[name] = np.array(Parallel(n_jobs=nj)(delayed(seed_run)(s, drop, tm) for s in range(10))); r = res[name]; print(f"{name:36s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}", flush=True)
print("\n| arm | n test | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p (paired, one-sided, vs plus5-like) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
b = res["train w/o F10, test non-F10 rows"]
for name, (drop, tm) in ARMS.items():
    r = res[name]; p = "" if name.startswith("train w/o") or name.startswith("headline") else f"{paired_greater(r[:,0], b[:,0])[1]:.3f}"
    print(f"| {name} | {int(tm.sum())} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | {p} |")
json.dump({k: v.tolist() for k, v in res.items()}, open(RESULTS_DIR / "audit_plus6_ab.json", "w"))
