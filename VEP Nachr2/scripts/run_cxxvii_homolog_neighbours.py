"""Idea 6: the 51 verified Cys-loop homolog rows (GABRB3 / GlyR, mapped onto CHRNA7 by structure alignment) as extra LABEL SOURCES for the
neighbour blocks of CHRNA7 queries (never as test rows, never as ExtraTrees training rows).  python scripts/run_cxxvii_homolog_neighbours.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
aug = pd.read_csv(RESULTS_DIR.parent / "data/raw/cysloop_aug_v3.csv") if False else __import__("pandas").read_csv(ROOT / "data/raw/cysloop_aug_v3.csv")
LABM = {"LOF": 0, "No net effect": 1, "GOF": 2}
n0 = len(y); ya = aug.effect.map(LABM).values; pa = aug.position.values.astype(float)
Y2 = np.r_[y, ya]; G2 = np.r_[gene, aug.subunit.values]; P2 = np.r_[pos, pa]
D3x = np.full((n0 + len(aug),) * 2, np.nan); D3x[:n0, :n0] = D3
def sel(q):
    return {"all 51": np.arange(n0, n0 + len(aug)), "core + identical-wt (31)": n0 + np.where(aug.map_quality.isin(["core", "identical_wt"]))[0],
            "identical wild-type only (15)": n0 + np.where(aug.map_quality == "identical_wt")[0], "none": np.array([], int)}[q]
def run(arm, s):
    ai = sel(arm); yp = np.zeros(n0, int)
    for tr, ts in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        src = np.r_[tr, ai]
        A = np.hstack([X[tr], neighbour_encoding(tr, src, G2, P2, Y2, loo=True), spatial_encoding(tr, src, D3x, P2, Y2, loo=True)])
        B = np.hstack([X[ts], neighbour_encoding(ts, src, G2, P2, Y2, loo=False), spatial_encoding(ts, src, D3x, P2, Y2, loo=False)])
        yp[ts] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return arm, s, sc(y, yp), f1_score(y[gene == "CHRNA7"], yp[gene == "CHRNA7"], average="macro")
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    arms = ["none", "all 51", "core + identical-wt (31)", "identical wild-type only (15)"]
    res = Parallel(n_jobs=12)(delayed(run)(a, s) for a in arms for s in range(s0, s0 + n))
    R = {a: np.array([r[2] for r in res if r[0] == a]) for a in arms}; A7 = {a: np.array([r[3] for r in res if r[0] == a]) for a in arms}
    json.dump({a: R[a].tolist() for a in arms} | {"a7|" + a: A7[a].tolist() for a in arms}, open(RESULTS_DIR / f"homolog_neighbours_s{s0}.json", "w"))
    b = R["none"]; print("| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change | p-value | CHRNA7-only macro |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        r = R[a]; print(f"| {a} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | " + ("| |" if a == "none" else f"{r[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(r[:,0], b[:,0])[1]:.3f} |") + f" {A7[a].mean():.3f} |")
