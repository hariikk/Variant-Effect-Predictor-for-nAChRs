"""How much do the audit-flagged row classes (datacheck/output/plus5_flag_by_row.csv, incl. the new F9 = engineered-background constructs) move the final model on the plus5 table?
Final ExtraTrees (msl2) + sequence + 3-D neighbour blocks, standard 5-fold CV, seeds 0-9. TEST set = rows with NO flag in every arm; arms differ only in which flagged rows may be in TRAINING (incl. neighbour encoders).
python -X utf8 scripts/audit_background_rows.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
VER = "plus5"
df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{VER}/final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(RESULTS_DIR / f"{VER}_X.npz")["X"]; D3 = np.load(RESULTS_DIR / f"d3_{VER}.npy"); assert len(X) == len(df)
y = df.effect.map(LAB).values; gene = df.subunit.values; pos = df.position.values.astype(float)
fb = pd.read_csv(ROOT.parent / "datacheck/output/plus5_flag_by_row.csv"); assert len(fb) == len(df)
fl = fb["flags"].fillna("").values; has = lambda t: np.array([t in f for f in fl]); clean = np.array([f == "" for f in fl])
ARMS = {"all rows in training": np.zeros(len(y), bool), "drop F9 engineered background": has("F9"), "drop F3 ligand pharmacology": has("F3"), "drop F9 + F3": has("F9") | has("F3"), "drop ALL flagged (F3-F9)": ~clean}
def seed_run(s, drop):
    yp = np.full(len(y), -1)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        tri = tr[~drop[tr]]; tei = te[clean[te]]
        A = np.hstack([X[tri], neighbour_encoding(tri, tri, gene, pos, y, loo=True), spatial_encoding(tri, tri, D3, pos, y, loo=True)])
        B = np.hstack([X[tei], neighbour_encoding(tei, tri, gene, pos, y, loo=False), spatial_encoding(tei, tri, D3, pos, y, loo=False)])
        yp[tei] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tri]).predict(B)
    return sc(y[clean], yp[clean])
nj = int(sys.argv[1]); res = {}
print(f"clean test rows: {int(clean.sum())} of {len(y)}; F9 rows {int(has('F9').sum())}, F3 rows {int(has('F3').sum())}", flush=True)
for name, drop in ARMS.items():
    res[name] = np.array(Parallel(n_jobs=nj)(delayed(seed_run)(s, drop) for s in range(10))); r = res[name]
    print(f"{name:32s} train n={int((~drop).sum()):4d} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}", flush=True)
print("\n| training rows | n train | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | delta macro | p (paired, one-sided, drop > all) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
b = res["all rows in training"]
for name, drop in ARMS.items():
    r = res[name]; p = "" if name.startswith("all") else f"{paired_greater(r[:,0], b[:,0])[1]:.3f}"
    print(f"| {name} | {int((~drop).sum())} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | {r[:,0].mean()-b[:,0].mean():+.4f} | {p} |")
json.dump({k: v.tolist() for k, v in res.items()}, open(RESULTS_DIR / "audit_background_rows.json", "w"))
