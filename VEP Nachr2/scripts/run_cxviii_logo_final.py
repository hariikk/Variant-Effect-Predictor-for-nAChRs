"""Run CXVIII: leave-one-subunit-out check of the final model (ExtraTrees leaf 2) with and without the neighbour blocks, 3 seeds. For a held-out subunit the blocks see no same-subunit labels (only priors)."""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
def one(s, enc):
    yp = np.zeros(len(y), int)
    for g in sorted(set(gene)):
        te = np.where(gene == g)[0]; tr = np.where(gene != g)[0]; A, B = [X[tr]], [X[te]]
        if enc: A += [neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]; B += [neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]
        yp[te] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), y[tr]).predict(np.hstack(B))
    return sc(y, yp)
res = {}
for enc in (False, True):
    r = np.array(Parallel(n_jobs=6)(delayed(one)(s, enc) for s in range(6))); res["blocks" if enc else "base"] = r.tolist(); print(f"leave-one-subunit-out ET leaf2 {'with blocks' if enc else 'base'}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}", flush=True)
(RESULTS_DIR / "logo_final.json").write_text(json.dumps(res))
