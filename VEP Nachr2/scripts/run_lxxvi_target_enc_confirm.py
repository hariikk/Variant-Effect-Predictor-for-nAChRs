"""Run LXXVI: confirm positional target encoding. (a) fresh seeds 10-19; (b) cross-paper neighbours only (neighbours that share any PMID with the query row are excluded from its encoding);
(c) leave-one-gene-out honesty check (ET).   python scripts/run_lxxvi_target_enc_confirm.py"""
import json
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut
from exp_common_plus import *
df, X, y, is_new = load_plus(); gene = df.subunit.values; pos = df.position.values.astype(float)
toks = [set(t.strip() for t in str(p).replace(",", ";").split(";") if t.strip()) for p in df.pmid]
share = np.array([[bool(a & b) for b in toks] for a in toks])
def enc(qi, ti, r, alpha, loo, xpaper):
    prior = np.bincount(y[ti], minlength=3) / len(ti)
    D = (np.abs(pos[qi][:, None] - pos[ti][None, :]) <= r) & (gene[qi][:, None] == gene[ti][None, :])
    if loo: D &= (qi[:, None] != ti[None, :])
    if xpaper: D &= ~share[np.ix_(qi, ti)]
    cnt = np.stack([(D & (y[ti][None, :] == c)).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.log1p(n)])
def mk(r, alpha=3, xpaper=False):
    return lambda a, b: (np.hstack([X[a], enc(a, a, r, alpha, True, xpaper)]), np.hstack([X[b], enc(b, a, r, alpha, False, xpaper)]))
ARMS = {"base": None, "enc r5": mk(5), "enc r3 a10": mk(3, 10), "enc r5 cross-paper only": mk(5, 3, True), "enc r3 a10 cross-paper only": mk(3, 10, True)}
res = {}
for dn, idx in (("orig763", np.where(~is_new)[0]), ("plus910", np.arange(len(df)))):
    for mn in ("ET", "RF", "CB"):
        for nm, fn in ARMS.items():
            res[f"{dn}|{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn, None, idx) for s in range(10, 20))
            b = res[f"{dn}|{mn}|base"]
            print(compare(f"{dn} {mn} {nm} (seeds 10-19)", b, res[f"{dn}|{mn}|{nm}"]) if nm != "base" else f"{dn} {mn} base (seeds 10-19): macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
# (c) leave-one-gene-out, ET, plus
def logo(fn, mn="ET"):
    yp = np.zeros(len(y), int)
    for tr, te in LeaveOneGroupOut().split(X, y, gene):
        Xtr, Xte = fn(tr, te) if fn else (X[tr], X[te]); m = MODELS[mn](0, 8).fit(Xtr, y[tr]); yp[te] = m.predict(Xte)
    return sc(y, yp)
for nm in ("base", "enc r5"):
    r = logo(ARMS[nm]); res[f"logo|ET|{nm}"] = r; print(f"leave-one-gene-out ET {nm}: macro {r[0]:.4f} micro {r[1]:.4f}", flush=True)
(RESULTS_DIR / "target_enc_confirm.json").write_text(json.dumps(res))
