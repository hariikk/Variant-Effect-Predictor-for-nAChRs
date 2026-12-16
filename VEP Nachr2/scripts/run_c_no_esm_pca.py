"""Run C: does the (label-free, transductive) ESM-2 PCA block matter? ET / RF / CB with the encoding, with and without the 16 esm2_pc columns (indices 59-74 of the 82 base features). Standard 5-fold CV, v3 table, 10 seeds.  python scripts/run_c_no_esm_pca.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import add_neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
keep = np.array([i for i in range(X.shape[1]) if not 59 <= i <= 74])
def mk(cols):
    return lambda tr, te: add_neighbour_encoding(X[:, cols], tr, te, gene, pos, y)
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, cols in (("all 82 + enc", np.arange(X.shape[1])), ("no ESM-PCA (66) + enc", keep)):
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, mk(cols)) for s in range(10))
        print(f"{mn} {nm}: macro {np.mean(res[f'{mn}|{nm}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{nm}'],0)[1]:.4f}", flush=True)
    print("   ", compare("no PCA vs all", res[f"{mn}|all 82 + enc"], res[f"{mn}|no ESM-PCA (66) + enc"]), flush=True)
(RESULTS_DIR / "no_esm_pca.json").write_text(json.dumps(res))
