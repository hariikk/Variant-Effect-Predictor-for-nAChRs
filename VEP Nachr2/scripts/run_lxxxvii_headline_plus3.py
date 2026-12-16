"""Run LXXXVII: headline on plus3 (940 rows = original table with 4 corrected labels + 177 new verified rows incl. 5 numbering-recovered); with the in-fold positional encoding (same-gene class fractions within +-5 residues + nearest-labelled-variant distance per class).
Fixed ET / RF / CB, standard 5-fold CV, 20 seeds (0-19), original 763 and plus 910. 95% CI = row bootstrap (2000) of the seed-averaged out-of-fold probabilities.   python scripts/run_lxxxvii_headline_plus3.py"""
import json
from joblib import Parallel, delayed
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score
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
def run(mn, idx, s, use_enc):
    P = np.zeros((len(idx), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tri, tei = idx[tr], idx[te]
        Xtr, Xte = (np.hstack([X[tri], enc(tri, tri, True)]), np.hstack([X[tei], enc(tei, tri, False)])) if use_enc else (X[tri], X[tei])
        P[te] = MODELS[mn](s).fit(Xtr, y[tri]).predict_proba(Xte)
    return P
def metrics(yt, yp): return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), matthews_corrcoef(yt, yp), balanced_accuracy_score(yt, yp), *f1_score(yt, yp, average=None)]
out = {}; rng = np.random.RandomState(0)
for dn, idx in (("plus3 940", np.arange(len(df))),):
    yt = y[idx]; boots = [rng.randint(0, len(idx), len(idx)) for _ in range(2000)]
    for mn in ("ET", "RF", "CB"):
        for use_enc in (False, True):
            Ps = Parallel(n_jobs=10)(delayed(run)(mn, idx, s, use_enc) for s in range(20)); per = np.array([metrics(yt, P.argmax(1)) for P in Ps]); Pm = np.mean(Ps, 0)
            b = np.array([metrics(yt[bi], Pm.argmax(1)[bi]) for bi in boots]); lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
            out[f"{dn}|{mn}|{'enc' if use_enc else 'base'}"] = dict(n=int(len(idx)), mean=per.mean(0).tolist(), seeds_macro=per[:, 0].tolist(), lo=lo.tolist(), hi=hi.tolist(), baseline=metrics(yt, np.zeros(len(idx), int)))
            print(dn, mn, "enc" if use_enc else "base", np.round(per.mean(0), 4), flush=True)
(RESULTS_DIR / "headline_enc_plus3.json").write_text(json.dumps(out))
