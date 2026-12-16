"""Run CXVI: label-neighbours in ESM-2 embedding space (columns 59-74 of the 82 features are 16 label-free ESM-2 PCA components).
Block = class fractions among the k nearest labelled TRAINING variants by Euclidean distance in the standardised 16-d space (+ mean distance), either across all subunits ('all') or within the same subunit ('same').
On top of seq + nl10 (ExtraTrees leaf 2 / RandomForest / CatBoost).   python scripts/run_cxvi_embedding_knn.py n_jobs seed0 seed1"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
E = X[:, 59:75]; E = (E - E.mean(0)) / (E.std(0) + 1e-9); DE = np.linalg.norm(E[:, None] - E[None], axis=2); SAME = gene[:, None] == gene[None, :]
def emb_block(q, t, loo, k, scope, alpha=2.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t)
    d = DE[np.ix_(q, t)].copy(); ok = np.ones_like(d, bool)
    if scope == "same": ok &= SAME[np.ix_(q, t)]
    if loo: ok &= q[:, None] != t[None, :]
    d = np.where(ok, d, np.inf); order = np.argsort(d, 1)[:, :k]; dk = np.take_along_axis(d, order, 1); valid = np.isfinite(dk)
    lab = yt[order]; cnt = np.stack([((lab == c) & valid).sum(1) for c in range(3)], 1).astype(float); n = valid.sum(1, keepdims=True).astype(float)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.where(valid, dk, 0).sum(1, keepdims=True) / np.maximum(n, 1)])
def mk(arm):
    def f(tr, te):
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]
        B = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]
        if arm != "ref":
            scope, k = arm.split("_"); k = int(k); A.append(emb_block(tr, tr, True, k, scope)); B.append(emb_block(te, tr, False, k, scope))
        return np.hstack(A), np.hstack(B)
    return f
def one(mn, arm, s):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        a, b = mk(arm)(tr, te); m = MODELS[mn](s)
        if mn == "ET": m.set_params(min_samples_leaf=2)
        yp[te] = np.asarray(m.fit(a, y[tr]).predict(b)).ravel()
    return sc(y, yp)
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); res = {}
for mn in ("ET", "RF", "CB"):
    for arm in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["ref", "all_5", "all_15", "same_5", "same_10"]):
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(one)(mn, arm, s) for s in range(S0, S1)); print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|ref"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"emb_knn_s{S0}.json").write_text(json.dumps(res))
