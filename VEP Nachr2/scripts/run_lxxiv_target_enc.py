"""Run LXXIV: within-fold positional-neighbourhood target encoding. For each row, class fractions (smoothed) of TRAINING rows within +-r residues of its CHRNA7-frame universal position
(all genes) and within +-r in the same gene; training rows use leave-one-out. Standard 5-fold CV, plus 910 table, 10 seeds.   python scripts/run_lxxiv_target_enc.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); u = universal_pos(df); gene = df.subunit.values
def enc(qi, ti, radii=((2, False), (5, False), (10, False), (3, True)), alpha=3.0, loo=False):
    prior = np.bincount(y[ti], minlength=3) / len(ti); out = []
    for r, same in radii:
        D = np.abs(u[qi][:, None] - u[ti][None, :]) <= r
        if same: D &= (gene[qi][:, None] == gene[ti][None, :])
        if loo: D &= (qi[:, None] != ti[None, :])
        cnt = np.stack([(D & (y[ti][None, :] == c)).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
        out += [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    return np.hstack(out)
def fold_enc(tri, tei, **kw): return np.hstack([X[tri], enc(tri, tri, loo=True, **kw)]), np.hstack([X[tei], enc(tei, tri, **kw)])
ARMS = {"base 82": None, "+ enc (r2,5,10 all-gene; r3 same-gene)": lambda a, b: fold_enc(a, b),
        "+ enc same-gene r3 only": lambda a, b: fold_enc(a, b, radii=((3, True),)), "+ enc all-gene r5 only": lambda a, b: fold_enc(a, b, radii=((5, False),))}
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        print(compare(f"{mn} {nm}", res[f"{mn}|base 82"], res[f"{mn}|{nm}"]) if nm != "base 82" else f"{mn} base 82: macro {np.mean(res[f'{mn}|base 82'],0)[0]:.4f} micro {np.mean(res[f'{mn}|base 82'],0)[1]:.4f}", flush=True)
(RESULTS_DIR / "target_enc.json").write_text(json.dumps(res))
