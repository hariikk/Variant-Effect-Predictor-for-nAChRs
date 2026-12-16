"""Run CII: per-class probability scaling to maximise macro-F1 (decision-rule tuning).
ET + encoding, v3 table, standard 5-fold CV. For each seed we take the out-of-fold class probabilities, then pick two multipliers (NNE, GOF; LOF fixed at 1)
on 4/5 of the ROWS and apply them to the remaining 1/5 (a second, row-level cross-fit), so the multipliers never see the rows they are applied to.
python scripts/run_cii_class_scaling.py [n_jobs]"""
import sys, json, itertools
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
def fold_fn(tr, te):
    return (np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True)]),
            np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False)]))
def oof_proba(mn, s):
    P = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        Xtr, Xte = fold_fn(tr, te); m = MODELS[mn](s); m.fit(Xtr, y[tr]); P[te] = m.predict_proba(Xte)
    return P
GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 13))
def best_mult(P, yt):
    best, bm = -1, (1, 1)
    for a, b in itertools.product(GRID, GRID):
        f = f1_score(yt, np.argmax(P * np.array([1, a, b]), 1), average="macro")
        if f > best: best, bm = f, (a, b)
    return bm
def one(mn, s):
    P = oof_proba(mn, s); base = sc(y, P.argmax(1)); yp = np.zeros(len(y), int); mults = []
    for a_idx, b_idx in StratifiedKFold(5, shuffle=True, random_state=s + 777).split(np.arange(len(y)), y):
        a, b = best_mult(P[a_idx], y[a_idx]); mults.append((a, b)); yp[b_idx] = np.argmax(P[b_idx] * np.array([1, a, b]), 1)
    return base, sc(y, yp), mults
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for mn in ("ET", "RF", "CB"):
    out = Parallel(n_jobs=nj)(delayed(one)(mn, s) for s in range(10))
    base = [o[0] for o in out]; arm = [o[1] for o in out]; mu = np.array([m for o in out for m in o[2]])
    res[mn] = dict(base=base, arm=arm, mults=mu.tolist())
    print(f"{mn} argmax {np.mean(base,0)[0]:.4f}/{np.mean(base,0)[1]:.4f}  scaled " + compare("scaled", base, arm) + f"  | mean mult NNE {mu[:,0].mean():.2f} GOF {mu[:,1].mean():.2f}", flush=True)
(RESULTS_DIR / "class_scaling.json").write_text(json.dumps(res))
