"""Run XC: learning curve on the v3 table. Within every standard 5-fold split the training part is randomly thinned to 25/50/75/100% (test fold unchanged); fixed ExtraTrees with and without
the positional encoding (computed from the thinned training rows only), 10 seeds.   python scripts/run_xc_learning_curve.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus('plus3'); gene = df.subunit.values; pos = df.position.values.astype(float)
def enc(qi, ti, loo, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def run(s, frac, use_enc):
    rng = np.random.RandomState(1000 + s); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        tr = np.sort(rng.choice(tr, int(round(frac * len(tr))), replace=False)) if frac < 1 else tr
        Xtr, Xte = (np.hstack([X[tr], enc(tr, tr, True)]), np.hstack([X[te], enc(te, tr, False)])) if use_enc else (X[tr], X[te])
        yp[te] = MODELS["ET"](s).fit(Xtr, y[tr]).predict(Xte)
    return sc(y, yp)
res = {}
for frac in (0.25, 0.5, 0.75, 1.0):
    for ue in (False, True):
        r = np.array(Parallel(n_jobs=10)(delayed(run)(s, frac, ue) for s in range(10))); res[f"{frac}|{'enc' if ue else 'base'}"] = r.tolist()
        print(f"train fraction {frac:.2f} {'enc ' if ue else 'base'} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f}", flush=True)
(RESULTS_DIR / "learning_curve.json").write_text(json.dumps(res))
