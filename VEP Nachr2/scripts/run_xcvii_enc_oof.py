"""Run XCVII: how training rows are encoded. Run 54 encodes training rows leave-one-out (LOO). The classic alternative is K-fold ("out-of-fold") encoding: split the training rows into K inner folds and encode each inner fold from the other K-1 folds only
(less overlap between a row's encoding and the labels the model is fitted on, at the price of a thinner neighbourhood). Also: LOO plus Gaussian noise on the training-side fractions.
Fixed ET / RF / CB, standard 5-fold CV, v3 table, 10 seeds.   python scripts/run_xcvii_enc_oof.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
def enc_oof(tr, k, s):
    out = np.zeros((len(tr), 7))
    for a, b in StratifiedKFold(k, shuffle=True, random_state=s + 500).split(tr, y[tr]):
        out[b] = neighbour_encoding(tr[b], tr[a], gene, pos, y, loo=False)
    return out
def mk(kind, s):
    def f(tr, te):
        Ete = neighbour_encoding(te, tr, gene, pos, y, loo=False)
        if kind == "loo": Etr = neighbour_encoding(tr, tr, gene, pos, y, loo=True)
        elif kind.startswith("kfold"): Etr = enc_oof(tr, int(kind[5:]), s)
        return np.hstack([X[tr], Etr]), np.hstack([X[te], Ete])
    return f
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
def run(mn, kind, s): return cv_seed(mn, X, y, s, None, mk(kind, s))
for mn in ("ET", "RF", "CB"):
    for kind in ("loo", "kfold5", "kfold10", "kfold20"):
        res[f"{mn}|{kind}"] = Parallel(n_jobs=nj)(delayed(run)(mn, kind, s) for s in range(10))
        ref = res.get(f"{mn}|loo"); print(f"{mn} {kind}: macro {np.mean(res[f'{mn}|{kind}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{kind}'],0)[1]:.4f}" + ("" if kind == "loo" else "  | " + compare("vs loo", ref, res[f"{mn}|{kind}"])), flush=True)
(RESULTS_DIR / "enc_oof.json").write_text(json.dumps(res))
