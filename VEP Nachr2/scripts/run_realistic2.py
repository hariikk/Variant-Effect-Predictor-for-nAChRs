"""Run 68: (a) per-species scores of the full model under random vs paper-grouped CV; (b) cross-subunit pooled neighbour block
(homologous positions via alpha7 universal position, all genes pooled, in-fold) added to the full model."""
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
gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
U = np.load(RESULTS_DIR / "universal_pos_plus3.npy"); assert len(U) == len(df)
G = make_paper_group_key(df); spc = df.species.values
zero = np.zeros(len(df), int)
ARMS = {"full": [], "full+xsub(r5)": [5], "full+xsub(r2)": [2], "full+xsub(r5,r2)": [5, 2]}

def run(arm, cv, s):
    yp = np.zeros(len(y), int)
    sp = (StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if cv == "random"
          else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G))
    for tr, ts in sp:
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]
        B = [X[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)]
        for r in ARMS[arm]:
            A.append(neighbour_encoding(tr, tr, zero, np.nan_to_num(U, nan=-999), y, loo=True, radius=r))
            B.append(neighbour_encoding(ts, tr, zero, np.nan_to_num(U, nan=-999), y, loo=False, radius=r))
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), y[tr])
        yp[ts] = m.predict(np.hstack(B))
    out = {"all": sc(y, yp)}
    for sname in ("human", "mouse", "rat"):
        k = spc == sname; out[sname] = sc(y[k], yp[k])
    return arm, cv, s, out

if __name__ == "__main__":
    seeds = range(10)
    res = Parallel(n_jobs=12)(delayed(run)(a, c, s) for a in ARMS for c in ("random", "paper") for s in seeds)
    R = {}
    for a, c, s, o in res: R.setdefault((a, c), []).append(o)
    json.dump({f"{a}|{c}": v for (a, c), v in R.items()}, open(RESULTS_DIR / "realistic2.json", "w"))
    print("| arm | CV | subset | macro-F1 | micro-F1 | NNE-F1 | LOF-F1 | GOF-F1 |\n|---|---|---|---|---|---|---|---|")
    for (a, c), v in R.items():
        for sub in ("all", "human", "mouse", "rat"):
            w = np.array([o[sub] for o in v])
            print(f"| {a} | {c} | {sub} | {w[:,0].mean():.4f} ± {w[:,0].std():.3f} | {w[:,1].mean():.4f} | {w[:,3].mean():.3f} | {w[:,2].mean():.3f} | {w[:,4].mean():.3f} |")
