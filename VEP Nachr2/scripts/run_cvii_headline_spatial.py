"""Run CVII: headline with both neighbour blocks. ET / RF / CB x {82 base, + sequence block (Run 54), + sequence + non-local 3D block (Run 66)}, 20 seeds, standard 5-fold CV, v3 table.
python scripts/run_cvii_headline_spatial.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding, structure_distance_matrix
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
D3 = structure_distance_matrix(gene, pos)
assert np.allclose(np.nan_to_num(D3, nan=-1), np.nan_to_num(np.load(RESULTS_DIR / "d3_plus3.npy"), nan=-1)), "module matrix differs from the experiment matrix"
def mk(arm):
    def f(tr, te):
        A, B = [X[tr]], [X[te]]
        if arm in ("seq", "seq+sp"): A.append(neighbour_encoding(tr, tr, gene, pos, y, loo=True)); B.append(neighbour_encoding(te, tr, gene, pos, y, loo=False))
        if arm == "seq+sp": A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(te, tr, D3, pos, y, loo=False))
        return np.hstack(A), np.hstack(B)
    return f
nj = int(sys.argv[1]); res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ("base", "seq", "seq+sp"):
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(20))
        r = np.array(res[f"{mn}|{arm}"]); print(f"{mn} {arm}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} F1 {r[:,2].mean():.3f}/{r[:,3].mean():.3f}/{r[:,4].mean():.3f}", flush=True)
    print("   " + compare("seq vs base", res[f"{mn}|base"], res[f"{mn}|seq"])); print("   " + compare("seq+sp vs seq", res[f"{mn}|seq"], res[f"{mn}|seq+sp"])); print("   " + compare("seq+sp vs base", res[f"{mn}|base"], res[f"{mn}|seq+sp"]), flush=True)
(RESULTS_DIR / "headline_spatial.json").write_text(json.dumps(res))
