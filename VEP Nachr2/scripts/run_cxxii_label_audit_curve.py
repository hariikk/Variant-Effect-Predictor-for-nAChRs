"""Idea 3 (analysis part, read-only): (a) rows the final model confidently disagrees with over 10 seeds of OOF predictions
(candidates for hand re-checking); (b) learning curve: score vs fraction of training rows kept, per species and class
(= expected return of collecting more data).  python scripts/run_cxxii_label_audit_curve.py"""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
import pandas as pd
def fold_feats(tr, ts):
    A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
    B = np.hstack([X[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)]); return A, B
def one(s, frac):
    rng = np.random.default_rng(s); P = np.zeros((len(y), 3)); yp = np.zeros(len(y), int)
    for tr, ts in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        if frac < 1: tr = np.sort(rng.choice(tr, int(len(tr) * frac), replace=False))   # drop training rows only
        A, B = fold_feats(tr, ts)
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr])
        P[ts] = m.predict_proba(B); yp[ts] = P[ts].argmax(1)
    return frac, s, P, yp
fracs = [0.4, 0.6, 0.8, 1.0]
res = Parallel(n_jobs=14)(delayed(one)(s, f) for f in fracs for s in range(10))
sp = df.species.values; cls = ["LOF", "NNE", "GOF"]
print("### Learning curve (test = every row, training rows subsampled inside each fold; 10 seeds)\n")
print("| training rows kept | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | rat macro | mouse macro | human macro |\n|---|---|---|---|---|---|---|---|---|---|")
for f in fracs:
    rr = [r for r in res if r[0] == f]
    sc_all = np.array([sc(y, r[3]) for r in rr]); sc_sp = {k: np.mean([f1_score(y[sp == k], r[3][sp == k], average="macro") for r in rr]) for k in ("rat", "mouse", "human")}
    print(f"| {int(f*100)}% | {sc_all[:,0].mean():.4f} | {sc_all[:,1].mean():.4f} | {sc_all[:,1].mean():.4f} | {sc_all[:,3].mean():.3f} | {sc_all[:,2].mean():.3f} | {sc_all[:,4].mean():.3f} | {sc_sp['rat']:.3f} | {sc_sp['mouse']:.3f} | {sc_sp['human']:.3f} |")
curve = {}
for f in fracs:
    rr = [r for r in res if r[0] == f]
    curve[str(f)] = {"all": [sc(y, r[3]) for r in rr], **{k: [f1_score(y[sp == k], r[3][sp == k], average="macro") for r in rr] for k in ("rat", "mouse", "human")}}
json.dump(curve, open(RESULTS_DIR / "learning_curve_s0.json", "w"))
P = np.mean([r[2] for r in res if r[0] == 1.0], 0); pt = P[np.arange(len(y)), y]
d = df[["species", "subunit", "position", "wildtype_aa", "variant_aa", "effect", "pmid", "doi", "technique"]].copy()
d["p_true_class"] = pt; d["pred"] = [cls[i] for i in P.argmax(1)]; d["p_pred"] = P.max(1)
bad = d[(pt < 0.08)].sort_values("p_true_class")
bad.to_csv(RESULTS_DIR / "label_audit_confident_disagreements.csv", index=False)
print(f"\n### Confident disagreements (OOF probability of the recorded label < 0.08): {len(bad)} rows of {len(d)}\n")
print("| recorded label | predicted | rows |\n|---|---|---|"); print("\n".join(f"| {a} | {b} | {n} |" for (a, b), n in bad.groupby(["effect", "pred"]).size().items()))
print("\nBy species:", bad.species.value_counts().to_dict(), "| share of rows:", {k: round(float((d.species == k).mean()), 3) for k in ("human", "mouse", "rat")})
pp = bad.pmid.astype(str).value_counts().head(12); allp = d.pmid.astype(str).value_counts()
print("\n| PMID | flagged rows | all rows of that paper |\n|---|---|---|"); print("\n".join(f"| {k} | {v} | {allp[k]} |" for k, v in pp.items()))
