"""Run LXXXVIII: where does the model work? Fixed ExtraTrees with the positional encoding (and without), standard 5-fold CV, 20 seeds on the v3 table (943 rows): confusion matrix, per-species and per-subunit scores
from the seed-averaged out-of-fold probabilities.   python scripts/run_lxxxviii_breakdown.py"""
import json
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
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
def run(s, use_enc):
    P = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xtr, Xte = (np.hstack([X[tr], enc(tr, tr, True)]), np.hstack([X[te], enc(te, tr, False)])) if use_enc else (X[tr], X[te])
        P[te] = MODELS["ET"](s).fit(Xtr, y[tr]).predict_proba(Xte)
    return P
out = {}
for tag, ue in (("base", False), ("enc", True)):
    Pm = np.mean(Parallel(n_jobs=10)(delayed(run)(s, ue) for s in range(20)), 0); yp = Pm.argmax(1)
    d = dict(confusion=confusion_matrix(y, yp).tolist(), overall=[f1_score(y, yp, average="macro"), f1_score(y, yp, average="micro")])
    d["species"] = {sp: dict(n=int((df.species == sp).sum()), macro=f1_score(y[df.species == sp], yp[df.species == sp], average="macro"), micro=f1_score(y[df.species == sp], yp[df.species == sp], average="micro")) for sp in ("human", "mouse", "rat")}
    d["gene"] = {g: dict(n=int((gene == g).sum()), micro=float((yp[gene == g] == y[gene == g]).mean()), lof=int(((y == 0) & (gene == g)).sum()), nne=int(((y == 1) & (gene == g)).sum()), gof=int(((y == 2) & (gene == g)).sum())) for g in sorted(set(gene))}
    out[tag] = d; print(tag, np.round(d["overall"], 4), flush=True)
(RESULTS_DIR / "breakdown_plus3.json").write_text(json.dumps(out))
