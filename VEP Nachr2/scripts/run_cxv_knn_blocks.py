"""Run CXV: k-nearest-neighbour versions of the neighbour blocks (always-informative, no empty neighbourhoods).
knn3d_k: class fractions among the k nearest labelled training variants of the same subunit in 3-D, separated by > 5 residues in sequence (+ their mean distance).
knnseq_k: same with distance measured along the sequence.  Arms on top of seq + nl10 (ref) -- 'add' -- or replacing the radius block -- 'rep'.
python scripts/run_cxv_knn_blocks.py n_jobs seed0 seed1"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
SAME = gene[:, None] == gene[None, :]; DP = np.abs(pos[:, None] - pos[None, :])
def knn_block(q, t, loo, k, mode, alpha=2.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t)
    d = D3[np.ix_(q, t)].copy() if mode == "3d" else np.where(SAME[np.ix_(q, t)], DP[np.ix_(q, t)], np.nan)
    ok = np.isfinite(d) & (DP[np.ix_(q, t)] > (5 if mode == "3d" else 0))
    if loo: ok &= q[:, None] != t[None, :]
    d = np.where(ok, d, np.inf); order = np.argsort(d, 1)[:, :k]; dk = np.take_along_axis(d, order, 1); valid = np.isfinite(dk)
    lab = yt[order]; cnt = np.stack([((lab == c) & valid).sum(1) for c in range(3)], 1).astype(float); n = valid.sum(1, keepdims=True).astype(float)
    md = np.where(valid, dk, 0).sum(1, keepdims=True) / np.maximum(n, 1)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), md])
def mk(arm):
    def f(tr, te):
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True)]; B = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False)]
        parts = arm.split("+") if arm != "ref" else ["nl10"]
        for p in parts:
            if p == "nl10": A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(te, tr, D3, pos, y, loo=False))
            else: mode, k = ("3d", int(p[5:])) if p.startswith("knn3d") else ("seq", int(p[6:])); A.append(knn_block(tr, tr, True, k, mode)); B.append(knn_block(te, tr, False, k, mode))
        return np.hstack(A), np.hstack(B)
    return f
def one(mn, arm, s):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        a, b = mk(arm)(tr, te); m = MODELS[mn](s); 
        if mn == "ET": m.set_params(min_samples_leaf=2)
        yp[te] = np.asarray(m.fit(a, y[tr]).predict(b)).ravel()
    return sc(y, yp)
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); res = json.load(open(RESULTS_DIR / f"knn_blocks_s{S0}.json")) if (len(sys.argv) > 4 and (RESULTS_DIR / f"knn_blocks_s{S0}.json").exists()) else {}
MODELS_RUN = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ET", "RF", "CB"]
ARMS = ["ref", "knn3d5", "knn3d3", "nl10+knn3d5", "nl10+knn3d10", "nl10+knnseq5"]
for mn in MODELS_RUN:
    for arm in ARMS:
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(one)(mn, arm, s) for s in range(S0, S1)); print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|ref"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"knn_blocks_s{S0}.json").write_text(json.dumps(res))
