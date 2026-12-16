"""Run LXXXV: RFE-LR feature selection (fit inside each training fold) on top of the positional encoding; k in {40, 60, 80} of the 89 columns, ET / RF / CB, plus 910, standard CV,
seeds 0-9 then the best k per model on seeds 10-19 and on the original 763.   python scripts/run_lxxxv_rfe_enc.py"""
import json
from joblib import Parallel, delayed
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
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
def run(mn, idx, s, k):
    yp = np.zeros(len(idx), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tri, tei = idx[tr], idx[te]; Xtr, Xte = np.hstack([X[tri], enc(tri, tri, True)]), np.hstack([X[tei], enc(tei, tri, False)])
        if k:
            keep = np.where(RFE(LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"), n_features_to_select=k, step=4).fit(StandardScaler().fit_transform(Xtr), y[tri]).support_)[0]; Xtr, Xte = Xtr[:, keep], Xte[:, keep]
        yp[te] = np.asarray(MODELS[mn](s).fit(Xtr, y[tri]).predict(Xte)).ravel()
    return sc(y[idx], yp)
res = {}; idx = np.arange(len(df))
for mn in ("ET", "RF", "CB"):
    for k in (None, 40, 60, 80):
        res[f"{mn}|sel|{k}"] = Parallel(n_jobs=10)(delayed(run)(mn, idx, s, k) for s in range(10)); b = res[f"{mn}|sel|None"]
        print(compare(f"{mn} select seeds0-9 k={k}", b, res[f"{mn}|sel|{k}"]) if k else f"{mn} k=None (all 89): macro {np.mean(b,0)[0]:.4f}", flush=True)
    best = max((40, 60, 80), key=lambda k: np.mean(res[f"{mn}|sel|{k}"], 0)[0])
    for dn, ix in (("plus910", np.arange(len(df))), ("orig763", np.where(~is_new)[0])):
        a = Parallel(n_jobs=10)(delayed(run)(mn, ix, s, best) for s in range(10, 20)); b = Parallel(n_jobs=10)(delayed(run)(mn, ix, s, None) for s in range(10, 20))
        res[f"{mn}|confirm|{dn}|{best}"] = a; res[f"{mn}|confirm|{dn}|None"] = b; print(compare(f"{mn} CONFIRM {dn} seeds10-19 k={best}", b, a), flush=True)
(RESULTS_DIR / "rfe_enc.json").write_text(json.dumps(res))
