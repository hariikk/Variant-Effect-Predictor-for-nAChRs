"""Run CIV: extensions of the non-local 3D neighbour encoding (Run CIII, nl_10).
Arms (all ADD columns to the Run 54 sequence encoding):
  nl10      same-subunit, own structure, |dpos|>5, <=10 A            (reference, +7 cols)
  nl10+xm10 plus cross-subunit neighbours in the CHRNA7 frame (7EKT chain A), |dU|>5, <=10 A, all genes
  nl10+xp10 plus the same in the 7EKT homopentamer (min over 5 chains)
  nl10+nl6  plus a second, tighter radius
  nl8+nl12  two radii instead of one
python scripts/run_civ_spatial2.py n_jobs seed0 seed1 [arms]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
U = np.load(RESULTS_DIR / "universal_pos_plus3.npy")
D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); DP = np.abs(pos[:, None] - pos[None, :])
DXM = np.load(RESULTS_DIR / "dxg_mono_plus3.npy"); DXP = np.load(RESULTS_DIR / "dxg_pent_plus3.npy"); DU = np.abs(U[:, None] - U[None, :])
def enc(q, t, loo, D, DS, R, alpha=3.0, maxd=30.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t); oh = np.stack([(yt == c) for c in range(3)], 0)
    d = D[np.ix_(q, t)]; ok = np.isfinite(d) & (DS[np.ix_(q, t)] > 5)
    if loo: ok &= q[:, None] != t[None, :]
    near = ok & (d <= R)
    cnt = np.stack([(near & oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(ok & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
BLOCKS = {"nl10": (D3, DP, 10), "nl6": (D3, DP, 6), "nl8": (D3, DP, 8), "nl12": (D3, DP, 12), "xm10": (DXM, DU, 10), "xp10": (DXP, DU, 10)}
def mk(arm):
    parts = [] if arm == "seq" else arm.split("+")
    def f(tr, te):
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True)]; B = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False)]
        for p in parts:
            D, DS, R = BLOCKS[p]; A.append(enc(tr, tr, True, D, DS, R)); B.append(enc(te, tr, False, D, DS, R))
        return np.hstack(A), np.hstack(B)
    return f
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ARMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["seq", "nl10", "nl10+xm10", "nl10+xp10", "nl10+nl6", "nl8+nl12"]
res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ARMS:
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(S0, S1))
        print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|nl10"] if f"{mn}|nl10" in res else res[f"{mn}|seq"], res[f"{mn}|{arm}"]) + ("  [vs seq]" if arm == "seq" else "  [vs nl10]"), flush=True)
(RESULTS_DIR / f"spatial2_s{S0}.json").write_text(json.dumps(res))
