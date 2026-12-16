"""Leave-one-subunit-out with and without the provenance columns (ExtraTrees leaf 2, 82 base features, 6 seeds).  The provenance columns carry no gene information,
so they may transfer to a subunit the model has never seen.  python scripts/run_cxxxi_logo_provenance.py"""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from exp_common_plus import *
from joblib import Parallel, delayed
from vep_nachr2.features.provenance import provenance_columns
df, X, y, _ = load_plus("plus3"); gene = df.subunit.values; PR = provenance_columns(df.technique, df.pathology)
def one(s, prov, drop_sp):
    Xb = np.hstack([X, PR]) if prov else X
    if drop_sp: Xb = np.delete(Xb, [44, 45, 46], axis=1)
    yp = np.zeros(len(y), int)
    for g in sorted(set(gene)):
        te = np.where(gene == g)[0]; tr = np.where(gene != g)[0]
        yp[te] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(Xb[tr], y[tr]).predict(Xb[te])
    return sc(y, yp)
arms = {"82 base features": (False, False), "+ provenance": (True, False), "base, species flag removed": (False, True), "+ provenance, species flag removed": (True, True)}
res = {k: np.array(Parallel(n_jobs=12)(delayed(one)(s, *v) for s in range(6))) for k, v in arms.items()}
json.dump({k: v.tolist() for k, v in res.items()}, open(RESULTS_DIR / "logo_provenance.json", "w"))
b = res["82 base features"]; print("| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change | p-value |\n|---|---|---|---|---|---|---|---|---|")
for k, r in res.items(): print(f"| {k} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | " + ("| |" if k.startswith("82") else f"{r[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(r[:,0], b[:,0])[1]:.3f} |"))
