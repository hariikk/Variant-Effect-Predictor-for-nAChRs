"""Run LXXV: sweep of the same-gene positional target encoding (radius, smoothing) on original 763 and plus 910, standard CV, 10 seeds, ET/RF/CB.   python scripts/run_lxxv_target_enc_sweep.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); u = universal_pos(df); gene = df.subunit.values; pos = df.position.values.astype(float)
def enc(qi, ti, radii, alpha, loo):
    prior = np.bincount(y[ti], minlength=3) / len(ti); out = []
    for r in radii:
        D = (np.abs(pos[qi][:, None] - pos[ti][None, :]) <= r) & (gene[qi][:, None] == gene[ti][None, :])
        if loo: D &= (qi[:, None] != ti[None, :])
        cnt = np.stack([(D & (y[ti][None, :] == c)).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
        out += [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    return np.hstack(out)
def mk(radii, alpha):
    return lambda a, b: (np.hstack([X[a], enc(a, a, radii, alpha, True)]), np.hstack([X[b], enc(b, a, radii, alpha, False)]))
ARMS = {"base": None, "r0": mk((0,), 3), "r1": mk((1,), 3), "r2": mk((2,), 3), "r3": mk((3,), 3), "r5": mk((5,), 3), "r8": mk((8,), 3), "r3 a=1": mk((3,), 1), "r3 a=10": mk((3,), 10), "r0+r3+r8": mk((0, 3, 8), 3)}
res = {}
for dn, idx in (("orig763", np.where(~is_new)[0]), ("plus910", np.arange(len(df)))):
    for mn in ("ET", "RF", "CB"):
        for nm, fn in ARMS.items():
            res[f"{dn}|{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn, None, idx) for s in range(10))
            b = res[f"{dn}|{mn}|base"]
            print(compare(f"{dn} {mn} {nm}", b, res[f"{dn}|{mn}|{nm}"]) if nm != "base" else f"{dn} {mn} base: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
(RESULTS_DIR / "target_enc_sweep.json").write_text(json.dumps(res))
