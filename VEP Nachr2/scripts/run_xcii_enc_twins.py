"""Run XCII: does the positional encoding profit from cross-species twins (identical gene/position/wild type/mutant in another species at distance 0)? Arm 'no twins' removes every neighbour with the same
variant key from the encoding of a row (training and test rows alike). Standard 5-fold CV, v3 table, 10 seeds, ET/RF/CB.   python scripts/run_xcii_enc_twins.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus('plus3'); gene = df.subunit.values; pos = df.position.values.astype(float)
key = (df.subunit.astype(str) + "|" + df.position.astype(str) + "|" + df.wildtype_aa.astype(str) + "|" + df.variant_aa.astype(str)).values
twin = key[:, None] == key[None, :]
def enc(qi, ti, loo, notwin, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    if notwin: S = S & ~twin[np.ix_(qi, ti)]
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def mk(nt): return lambda a, b: (np.hstack([X[a], enc(a, a, True, nt)]), np.hstack([X[b], enc(b, a, False, nt)]))
ARMS = {"base": None, "enc": mk(False), "enc, twins removed": mk(True)}
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        b = res[f"{mn}|base"]
        print(compare(f"{mn} {nm}", b, res[f"{mn}|{nm}"]) if nm != "base" else f"{mn} base: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
(RESULTS_DIR / "enc_twins.json").write_text(json.dumps(res))
