"""Run XCVIII: blends of models trained on different views. ET trained on (a) base 82 features, (b) + encoding r=5, (c) + encoding r=3, (d) + encoding r=8; blend = mean of class probabilities.
Standard 5-fold CV, v3 table, 10 seeds.   python scripts/run_xcviii_blends.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
def views(tr, te, kind):
    if kind == "base": return X[tr], X[te]
    r = int(kind[1:]); return np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True, radius=r)]), np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False, radius=r)])
def seed_run(mn, s):
    P = {k: np.zeros((len(y), 3)) for k in ("base", "r3", "r5", "r8")}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        for k in P: a, b = views(tr, te, k); P[k][te] = MODELS[mn](s).fit(a, y[tr]).predict_proba(b)
    arms = {"base": P["base"], "enc r5": P["r5"], "blend r3+r5+r8": (P["r3"] + P["r5"] + P["r8"]) / 3, "blend base+r5": (P["base"] + P["r5"]) / 2, "blend base+r3+r5+r8": sum(P.values()) / 4}
    return {k: sc(y, v.argmax(1)) for k, v in arms.items()}
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for mn in ("ET", "RF", "CB"):
    out = Parallel(n_jobs=nj)(delayed(seed_run)(mn, s) for s in range(10))
    for k in out[0]: res[f"{mn}|{k}"] = [o[k] for o in out]
    for k in out[0]: print(f"{mn} {k}: macro {np.mean(res[f'{mn}|{k}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{k}'],0)[1]:.4f}" + ("" if k == "enc r5" else "  | " + compare("vs enc r5", res[f"{mn}|enc r5"], res[f"{mn}|{k}"])), flush=True)
(RESULTS_DIR / "blends.json").write_text(json.dumps(res))
