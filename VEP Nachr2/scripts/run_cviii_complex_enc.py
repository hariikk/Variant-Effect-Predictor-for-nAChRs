"""Run CVIII: neighbours inside the real assembled complexes (9DMG muscle, 6CNJ a4b2, 6PV7 a3b4, 7EKT a7 pentamer), including other subunits at the interfaces.
Arms (all on top of the Run 54 sequence block):
  nl10      reference (within one chain, |dpos|>5, 10 A)
  cxa10     complex-level block instead of nl10: any labelled training variant in the complex (same or other subunit) within 10 A; same-subunit pairs need |dpos|>5
  nl10+cxb10  nl10 plus a block of ONLY other-subunit neighbours (interfaces)
  cxa8 / cxa12   radius check for cxa
python scripts/run_cviii_complex_enc.py n_jobs seed0 seed1 [arms]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); DCX = np.load(RESULTS_DIR / "dcx_plus3.npy"); DIFF = gene[:, None] != gene[None, :]; DP = np.abs(pos[:, None] - pos[None, :])
def cx(q, t, loo, R, only_other, alpha=3.0, maxd=30.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t); oh = np.stack([(yt == c) for c in range(3)], 0)
    d = DCX[np.ix_(q, t)]; diff = DIFF[np.ix_(q, t)]
    ok = np.isfinite(d) & (diff | ((~only_other) & (DP[np.ix_(q, t)] > 5)))
    if loo: ok &= q[:, None] != t[None, :]
    near = ok & (d <= R)
    cnt = np.stack([(near & oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(ok & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
def mk(arm):
    def f(tr, te):
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True)]; B = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False)]
        if arm == "seq": pass
        elif arm == "nl10": A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(te, tr, D3, pos, y, loo=False))
        elif arm.startswith("cxa"): R = float(arm[3:]); A.append(cx(tr, tr, True, R, False)); B.append(cx(te, tr, False, R, False))
        elif arm == "nl10+cxb10":
            A += [spatial_encoding(tr, tr, D3, pos, y, loo=True), cx(tr, tr, True, 10, True)]; B += [spatial_encoding(te, tr, D3, pos, y, loo=False), cx(te, tr, False, 10, True)]
        return np.hstack(A), np.hstack(B)
    return f
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ARMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["nl10", "cxa10", "nl10+cxb10", "cxa8", "cxa12"]; res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ARMS:
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(S0, S1))
        print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|nl10"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"complex_enc_s{S0}.json").write_text(json.dumps(res))
