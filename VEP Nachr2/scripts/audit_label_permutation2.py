"""Leak check 2 (paired, 12 shuffles each): within-gene label shuffle; arms = no encoding, correct encoding (LOO for training rows), and a deliberately LEAKY control (training rows encoded WITHOUT leave-one-out, i.e. their own label included) to show the test can detect a leak.
python scripts/audit_label_permutation2.py"""
from exp_common_plus import *
import run_xciii_more_models as R
from joblib import Parallel, delayed
df, X, y0, _ = load_plus("plus3"); gene = df.subunit.values
def one(rep, mode):
    rng = np.random.RandomState(1000 + rep); yy = y0.copy()
    for g in set(gene): i = np.where(gene == g)[0]; yy[i] = rng.permutation(yy[i])
    R.y = yy; yp = np.zeros(len(yy), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, yy):
        if mode == "none": Xtr, Xte = X[tr], X[te]
        else: Xtr, Xte = np.hstack([X[tr], R.enc(tr, tr, mode == "correct")]), np.hstack([X[te], R.enc(te, tr, False)])
        yp[te] = MODELS["ET"](rep).fit(Xtr, yy[tr]).predict(Xte)
    return f1_score(yy, yp, average="macro")
out = {m: np.array(Parallel(n_jobs=4)(delayed(one)(r, m) for r in range(12))) for m in ("none", "correct", "leaky")}
for m, v in out.items(): print(f"within-gene shuffled labels, ET, {m:8s}: macro {v.mean():.3f} (sd {v.std():.3f})")
from vep_nachr2.stats import paired_greater
print("correct vs none paired p (one-sided, enc better):", round(paired_greater(out['correct'], out['none'])[1], 3), "diff", round((out['correct'] - out['none']).mean(), 4))
