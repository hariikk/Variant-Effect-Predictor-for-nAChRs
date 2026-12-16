"""Run CVI: sensitivity of the non-local 3D block to its two design choices (sequence-separation cut-off, radius vs Gaussian kernel).
Reference = min_seq_sep 5, hard radius 10 A (Run 66 choice). Arms: ss2, ss10, ss0 (no exclusion), k6, k8 (Gaussian kernel sigma 6/8 A instead of a hard radius).
python scripts/run_cvi_spatial_sens.py n_jobs seed0 seed1"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
def kern(q, t, loo, sigma, sep=5.0, alpha=3.0, maxd=30.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t); oh = np.stack([(yt == c) for c in range(3)], 0)
    d = D3[np.ix_(q, t)]; ok = np.isfinite(d) & (np.abs(pos[q][:, None] - pos[t][None, :]) > sep)
    if loo: ok &= q[:, None] != t[None, :]
    w = np.where(ok, np.exp(-0.5 * (np.nan_to_num(d, nan=1e9) / sigma) ** 2), 0.0)
    cnt = np.stack([(w * oh[c][None]).sum(1) for c in range(3)], 1); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(ok & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
def blk(arm, q, t, loo):
    if arm == "ref": return spatial_encoding(q, t, D3, pos, y, loo=loo)
    if arm.startswith("ss"): return spatial_encoding(q, t, D3, pos, y, loo=loo, min_seq_sep=float(arm[2:]))
    return kern(q, t, loo, float(arm[1:]))
def mk(arm):
    def f(tr, te):
        return (np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), blk(arm, tr, tr, True)]),
                np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), blk(arm, te, tr, False)]))
    return f
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ARMS = ["ref", "ss0", "ss2", "ss10", "k6", "k8"]; res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ARMS:
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(S0, S1))
        print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|ref"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"spatial_sens_s{S0}.json").write_text(json.dumps(res))
