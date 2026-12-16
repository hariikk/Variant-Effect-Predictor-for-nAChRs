"""Run LXXXII: small hyper-parameter grid for ExtraTrees / RandomForest on top of the positional encoding (Run 54 recipe). Select on seeds 0-9 (plus 910), confirm the winner on seeds 10-19 on BOTH tables
against the default (500 trees, min_samples_leaf 3, sqrt features). Standard 5-fold CV.   python scripts/run_lxxxii_et_grid_enc.py"""
import json, itertools
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); gene = df.subunit.values; pos = df.position.values.astype(float)
def enc(qi, ti, loo, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def folds(idx, s):
    out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tri, tei = idx[tr], idx[te]; out.append((tri, tei, np.hstack([X[tri], enc(tri, tri, True)]), np.hstack([X[tei], enc(tei, tri, False)])))
    return out
def make(kind, cfg, s):
    leaf, mf, cw = cfg; cls = ExtraTreesClassifier if kind == "ET" else RandomForestClassifier
    return cls(500, min_samples_leaf=leaf, max_features=mf, class_weight=cw, n_jobs=1, random_state=s)
def score(kind, cfg, idx, s, F):
    yp = np.zeros(len(idx), int); pos_in = {g: i for i, g in enumerate(idx)}
    for tri, tei, Xtr, Xte in F:
        yp[[pos_in[t] for t in tei]] = make(kind, cfg, s).fit(Xtr, y[tri]).predict(Xte)
    return sc(y[idx], yp)
res = {}
grid = list(itertools.product((1, 2, 3, 5), ("sqrt", 0.2, 0.4), ("balanced_subsample",))) + [(3, "sqrt", "balanced"), (3, "sqrt", None)]
default = (3, "sqrt", "balanced_subsample")
for kind in ("ET", "RF"):
    idx = np.arange(len(df)); Fs = {s: folds(idx, s) for s in range(10)}
    for cfg in grid:
        r = Parallel(n_jobs=10)(delayed(score)(kind, cfg, idx, s, Fs[s]) for s in range(10)); res[f"{kind}|sel|{cfg}"] = r
        print(kind, "select plus910", cfg, f"macro {np.mean(r,0)[0]:.4f} micro {np.mean(r,0)[1]:.4f}", flush=True)
    best = max(grid, key=lambda c: np.mean(res[f"{kind}|sel|{c}"], 0)[0]); print(kind, "BEST on seeds 0-9:", best, flush=True)
    for dn, idx2 in (("plus910", np.arange(len(df))), ("orig763", np.where(~is_new)[0])):
        Fc = {s: folds(idx2, s) for s in range(10, 20)}
        a = Parallel(n_jobs=10)(delayed(score)(kind, best, idx2, s, Fc[s]) for s in range(10, 20)); b = Parallel(n_jobs=10)(delayed(score)(kind, default, idx2, s, Fc[s]) for s in range(10, 20))
        res[f"{kind}|confirm|{dn}|best"] = a; res[f"{kind}|confirm|{dn}|default"] = b
        print(compare(f"{kind} CONFIRM {dn} seeds10-19 best {best}", b, a), flush=True)
(RESULTS_DIR / "et_grid_enc.json").write_text(json.dumps(res, default=str))
