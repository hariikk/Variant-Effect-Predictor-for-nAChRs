"""Model-side screen on top of the final feature blocks: more trees, species x class sample weights, and soft-vote ensembles of
ExtraTrees / RandomForest / CatBoost (all trained on identical in-fold features).  python scripts/run_cxxv_model_side.py [first_seed] [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
sp = df.species.values.astype(str)
def one(s):
    P = {}; 
    for tr, ts in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        B = np.hstack([X[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)])
        cell = np.array([a + str(b) for a, b in zip(sp[tr], y[tr])]); cnt = {c: (cell == c).sum() for c in set(cell)}
        w = np.array([1.0 / cnt[c] for c in cell]); w *= len(w) / w.sum()
        ms = {"ET500": ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s),
              "ET2000": ExtraTreesClassifier(2000, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s),
              "RF500": RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s),
              "CB": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1)}
        pr = {k: m.fit(A, y[tr]).predict_proba(B) for k, m in ms.items()}
        pr["ETw"] = ExtraTreesClassifier(500, min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr], sample_weight=w).predict_proba(B)
        pr["ET+CB"] = (pr["ET500"] + pr["CB"]) / 2; pr["ET+RF"] = (pr["ET500"] + pr["RF500"]) / 2; pr["ET+RF+CB"] = (pr["ET500"] + pr["RF500"] + pr["CB"]) / 3
        pr["2ET+CB"] = (2 * pr["ET500"] + pr["CB"]) / 3
        for k, v in pr.items(): P.setdefault(k, np.zeros((len(y), 3)))[ts] = v
    return s, {k: sc(y, v.argmax(1)) for k, v in P.items()}
if __name__ == "__main__":
    s0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    res = Parallel(n_jobs=10)(delayed(one)(s) for s in range(s0, s0 + n))
    arms = list(res[0][1]); R = {a: np.array([r[1][a] for r in res]) for a in arms}
    json.dump({a: R[a].tolist() for a in arms}, open(RESULTS_DIR / f"model_side_s{s0}.json", "w"))
    b = R["ET500"]; print("| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change | p-value |\n|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        r = R[a]; print(f"| {a} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | " + ("| |" if a == "ET500" else f"{r[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(r[:,0], b[:,0])[1]:.3f} |"))
