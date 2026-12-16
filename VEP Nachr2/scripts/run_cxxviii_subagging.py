"""Idea 7: 'sub-bagging'.  The pooled 20-seed ensemble of Run 66 scores higher than any single model; is that a deployable gain?
Inside every outer training fold, train M ExtraTrees members, each on its own random subsample (fraction f) of the training rows with ITS OWN
in-fold encodings (labels of that subsample only), and average the probabilities.  Test rows are encoded from each member's subsample only.
python scripts/run_cxxviii_subagging.py [n_seeds] [first_seed]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
def member(tr, ts, seed, X_, trees=300):
    A = np.hstack([X_[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
    B = np.hstack([X_[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)])
    return ExtraTreesClassifier(trees, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=seed).fit(A, y[tr]).predict_proba(B)
def run(s, cfgs):
    rng = np.random.default_rng(s); P = {k: np.zeros((len(y), 3)) for k in cfgs}
    for tr, ts in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        full = member(tr, ts, s, X, 500)
        for k, (M, f, incl) in cfgs.items():
            if k == "full train (reference)": P[k][ts] = full; continue
            ps = [member(np.sort(rng.choice(tr, int(len(tr) * f), replace=False)), ts, s * 100 + m, X) for m in range(M)]
            P[k][ts] = (np.sum(ps, 0) + (full if incl else 0)) / (M + (1 if incl else 0))
    return s, {k: sc(y, v.argmax(1)) for k, v in P.items()}
CFG = {"full train (reference)": (1, 1.0, False), "10 members x 80%": (10, 0.8, False), "20 members x 80%": (20, 0.8, False),
       "20 members x 70%": (20, 0.7, False), "20 members x 90%": (20, 0.9, False), "20 x 80% + full-train model": (20, 0.8, True)}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    res = Parallel(n_jobs=12)(delayed(run)(s, CFG) for s in range(s0, s0 + n))
    R = {k: np.array([r[1][k] for r in res]) for k in CFG}; json.dump({k: v.tolist() for k, v in R.items()}, open(RESULTS_DIR / f"subagging_s{s0}.json", "w"))
    b = R["full train (reference)"]; print("| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change | p-value |\n|---|---|---|---|---|---|---|---|---|")
    for k, r in R.items():
        print(f"| {k} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | " + ("| |" if k.startswith("full") else f"{r[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(r[:,0], b[:,0])[1]:.3f} |"))
