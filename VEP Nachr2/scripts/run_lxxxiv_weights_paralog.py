"""Run LXXXIV: two cheap add-ons on top of the positional encoding (hard5 + nearest): (a) down-weighting non-human (mouse / rat) rows in training, (b) a paralog block (other genes whose aligned CHRNA7-frame position is within +-2
of the query; class fractions + count) added to the same-gene encoding. Standard 5-fold CV, 910 rows, seeds 0-9.   python scripts/run_lxxxiv_weights_paralog.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); gene = df.subunit.values; pos = df.position.values.astype(float); u = universal_pos(df); human = (df.species.values == "human")
def enc(qi, ti, loo, para, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]; N = ~S
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    if para:
        du = np.abs(u[qi][:, None] - u[ti][None, :]); Dp = N & (du <= 2)
        cp = np.stack([(Dp & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); npp = cp.sum(1, keepdims=True); out += [(cp + alpha * prior) / (npp + alpha), np.log1p(npp)]
    return np.hstack(out)
def mk(para): return lambda a, b: (np.hstack([X[a], enc(a, a, True, para)]), np.hstack([X[b], enc(b, a, False, para)]))
W = lambda w: np.where(human, 1.0, w)
ARMS = {"enc": (mk(False), None), "enc + weights 0.5 (non-human)": (mk(False), W(0.5)), "enc + weights 0.75": (mk(False), W(0.75)), "enc + paralog block": (mk(True), None)}
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, (fn, w) in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn, w) for s in range(10))
        b = res[f"{mn}|enc"]
        print(compare(f"{mn} {nm}", b, res[f"{mn}|{nm}"]) if nm != "enc" else f"{mn} enc: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
(RESULTS_DIR / "weights_paralog.json").write_text(json.dumps(res))
