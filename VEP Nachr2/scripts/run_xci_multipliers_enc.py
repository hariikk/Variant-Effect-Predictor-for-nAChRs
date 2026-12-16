"""Run XCI: per-class decision multipliers on the out-of-fold probabilities of the encoded ExtraTrees (v3 table). Multipliers (NNE, GOF relative to LOF) are chosen on seeds 0-9 to maximise macro-F1 of the seed-averaged
probabilities and then evaluated per seed on the fresh seeds 10-19 (and vice versa).   python scripts/run_xci_multipliers_enc.py"""
import json, itertools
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
def run(s):
    P = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        P[te] = MODELS["ET"](s).fit(np.hstack([X[tr], enc(tr, tr, True)]), y[tr]).predict_proba(np.hstack([X[te], enc(te, tr, False)]))
    return P
Ps = Parallel(n_jobs=10)(delayed(run)(s) for s in range(20)); A, B = Ps[:10], Ps[10:]
grid = [np.array([1.0, a, b]) for a in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5) for b in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)]
def score(Plist, w): return np.array([[f1_score(y, (P * w).argmax(1), average="macro"), f1_score(y, (P * w).argmax(1), average="micro")] for P in Plist])
res = {}
for nm, (sel, ev) in (("select 0-9 -> test 10-19", (A, B)), ("select 10-19 -> test 0-9", (B, A))):
    best = max(grid, key=lambda w: f1_score(y, (np.mean(sel, 0) * w).argmax(1), average="macro"))
    a, b = score(ev, best), score(ev, np.ones(3)); d = a[:, 0].mean() - b[:, 0].mean(); p = paired_greater(a[:, 0], b[:, 0])[1]
    res[nm] = dict(best=best.tolist(), with_mult=a.tolist(), without=b.tolist())
    print(f"{nm}: multipliers LOF/NNE/GOF {best} macro {a[:,0].mean():.4f} micro {a[:,1].mean():.4f} vs plain {b[:,0].mean():.4f}/{b[:,1].mean():.4f} d {d:+.4f} p {p:.3f}", flush=True)
(RESULTS_DIR / "multipliers_enc.json").write_text(json.dumps(res))
