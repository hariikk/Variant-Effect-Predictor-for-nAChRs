"""Leak check by label permutation: with labels shuffled the whole pipeline (incl. the in-fold positional encoding) must fall to chance level. (a) global shuffle, (b) shuffle within gene (keeps gene priors).
ET, standard 5-fold CV, v3 table.  python scripts/audit_label_permutation.py"""
from exp_common_plus import *
import run_xciii_more_models as R
df, X, y0, _ = load_plus("plus3"); rng = np.random.RandomState(123)
def cv(yy, use_enc, s):
    R.y = yy; yp = np.zeros(len(yy), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, yy):
        Xtr, Xte = (np.hstack([X[tr], R.enc(tr, tr, True)]), np.hstack([X[te], R.enc(te, tr, False)])) if use_enc else (X[tr], X[te])
        yp[te] = MODELS["ET"](s, 4).fit(Xtr, yy[tr]).predict(Xte)
    return f1_score(yy, yp, average="macro"), f1_score(yy, yp, average="micro")
gene = df.subunit.values
for nm in ("global shuffle", "within-gene shuffle"):
    for use_enc in (False, True):
        out = []
        for rep in range(5):
            yy = y0.copy()
            if nm == "global shuffle": yy = rng.permutation(yy)
            else:
                for g in set(gene): i = np.where(gene == g)[0]; yy[i] = rng.permutation(yy[i])
            out.append(cv(yy, use_enc, rep))
        print(f"{nm:20s} {'with enc' if use_enc else 'no enc  '} macro {np.mean([o[0] for o in out]):.3f} micro {np.mean([o[1] for o in out]):.3f}", flush=True)
R.y = y0
