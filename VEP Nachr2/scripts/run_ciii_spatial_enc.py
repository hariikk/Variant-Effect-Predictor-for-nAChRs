"""Run CIII: 3D (within-subunit) neighbour encoding vs sequence-window encoding. Fixed ET/RF/CB, standard 5-fold CV, v3 table, 10 seeds.
Arms: seq (Run 54), seq+3D(R), seq+3D-nonlocal(R; |dpos|>5 only), 3D only.   python scripts/run_ciii_spatial_enc.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); DP = np.abs(pos[:, None] - pos[None, :])
def enc3d(q, t, loo, R, nonlocal_, alpha=3.0, maxd=30.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t); oh = np.stack([(yt == c) for c in range(3)], 0)
    d = D3[np.ix_(q, t)].copy(); ok = np.isfinite(d)
    if loo: ok &= q[:, None] != t[None, :]
    if nonlocal_: ok &= DP[np.ix_(q, t)] > 5
    near = ok & (d <= R)
    cnt = np.stack([(near & oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(ok & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
def mk(arm):
    def f(tr, te):
        seq_tr = neighbour_encoding(tr, tr, gene, pos, y, loo=True); seq_te = neighbour_encoding(te, tr, gene, pos, y, loo=False)
        if arm == "seq": return np.hstack([X[tr], seq_tr]), np.hstack([X[te], seq_te])
        kind, R = arm.split("_"); R = float(R)
        a, b = enc3d(tr, tr, True, R, kind == "nl"), enc3d(te, tr, False, R, kind == "nl")
        if kind == "only": return np.hstack([X[tr], a]), np.hstack([X[te], b])
        return np.hstack([X[tr], seq_tr, a]), np.hstack([X[te], seq_te, b])
    return f
ARMS = ["seq", "s3_8", "s3_12", "nl_10", "nl_14", "only_10"]
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
S0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0; S1 = int(sys.argv[3]) if len(sys.argv) > 3 else 10
if len(sys.argv) > 4: ARMS = sys.argv[4].split(",")
TAG = "" if S0 == 0 else f"_s{S0}"
for mn in ("ET", "RF", "CB"):
    for arm in ARMS:
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(S0, S1))
        print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|seq"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"spatial_enc{TAG}.json").write_text(json.dumps(res))
