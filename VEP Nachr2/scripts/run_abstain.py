"""Run 69: abstain / reject option. Confidence = max class probability of the fixed ExtraTrees (full model, v3);
macro/micro-F1 on the most confident X% of rows. Random and paper-grouped CV, 10 seeds, pooled out-of-fold."""
import sys, warnings, json; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from vep_nachr2.data.loader import make_paper_group_key
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, _ = load_plus("plus3")
gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); G = make_paper_group_key(df)
def run(cv, s):
    P = np.zeros((len(y), 3))
    sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if cv == "random" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G)
    for tr, ts in sp:
        A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        B = np.hstack([X[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)])
        P[ts] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict_proba(B)
    return cv, s, P
if __name__ == "__main__":
    res = Parallel(n_jobs=12)(delayed(run)(c, s) for c in ("random", "paper") for s in range(10))
    print("| CV | coverage | macro-F1 | micro-F1 | NNE-F1 | LOF-F1 | GOF-F1 |\n|---|---|---|---|---|---|---|")
    for cv in ("random", "paper"):
        for cov in (1.0, 0.8, 0.6, 0.4):
            r = []
            for c, s, P in res:
                if c != cv: continue
                conf = P.max(1); k = conf >= np.quantile(conf, 1 - cov) if cov < 1 else np.ones(len(y), bool)
                r.append(sc(y[k], P[k].argmax(1)))
            r = np.array(r); print(f"| {cv} | {cov:.0%} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} |")
