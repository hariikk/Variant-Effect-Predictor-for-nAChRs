"""Run CXVII: the final model on the ORIGINAL 763 rows (the table of Runs 45-57) for continuity: ExtraTrees leaf 2, base / + sequence block / + both blocks, 20 seeds, standard 5-fold CV.
Rows added later (v3 table) are never in the training or test folds. python scripts/run_cxvii_orig763.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); idx = np.where(~is_new)[0]
print("rows:", len(idx), np.bincount(y[idx]))
def mk(arm):
    def f(tr, te):
        A, B = [X[tr]], [X[te]]
        if arm in ("seq", "seq+sp"): A.append(neighbour_encoding(tr, tr, gene, pos, y, loo=True)); B.append(neighbour_encoding(te, tr, gene, pos, y, loo=False))
        if arm == "seq+sp": A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(te, tr, D3, pos, y, loo=False))
        return np.hstack(A), np.hstack(B)
    return f
def one(arm, s, leaf):
    yp = np.zeros(len(idx), int)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tr, te = idx[a], idx[b]; Xtr, Xte = mk(arm)(tr, te); yp[b] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=leaf, n_jobs=1, random_state=s).fit(Xtr, y[tr]).predict(Xte)
    return sc(y[idx], yp)
nj = int(sys.argv[1]); res = {}
for leaf in (3, 2):
    for arm in ("base", "seq", "seq+sp"):
        res[f"leaf{leaf}|{arm}"] = Parallel(n_jobs=nj)(delayed(one)(arm, s, leaf) for s in range(20)); r = np.array(res[f"leaf{leaf}|{arm}"])
        print(f"orig763 ET leaf{leaf} {arm}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}", flush=True)
    print("   " + compare("seq+sp vs seq", res[f"leaf{leaf}|seq"], res[f"leaf{leaf}|seq+sp"]), flush=True)
(RESULTS_DIR / "orig763_final.json").write_text(json.dumps(res))
