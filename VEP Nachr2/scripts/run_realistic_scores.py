"""Realistic final-model score on v3 under random 5-fold CV vs paper-grouped CV (PMID + variant-key components).
Arms: base82 | +seq neighbours | +seq+3D (full) | full minus species one-hot | full minus gene one-hot.
Encodings are computed in-fold (neighbour_encoding / spatial_encoding, loo for training rows)."""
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
NAMES = json.load(open(RESULTS_DIR / "plus3_feature_names.json"))
G = make_paper_group_key(df)
sp_cols = [i for i, n in enumerate(NAMES) if "species" in n.lower()]
gn_cols = [i for i, n in enumerate(NAMES) if n.startswith("subunit_") or n.startswith("gene_")]
ARMS = {"base82": dict(seq=0, sp=0, drop=[]), "base82+seq": dict(seq=1, sp=0, drop=[]),
        "full": dict(seq=1, sp=1, drop=[]), "full-species": dict(seq=1, sp=1, drop=sp_cols),
        "full-geneOH": dict(seq=1, sp=1, drop=gn_cols), "full-species-geneOH": dict(seq=1, sp=1, drop=sp_cols + gn_cols)}

def run(arm, cv, s):
    a = ARMS[arm]; keep = [i for i in range(X.shape[1]) if i not in a["drop"]]; Xb = X[:, keep]
    yp = np.zeros(len(y), int)
    sp = (StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if cv == "random"
          else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G))
    for tr, ts in sp:
        A, B = [Xb[tr]], [Xb[ts]]
        if a["seq"]: A.append(neighbour_encoding(tr, tr, gene, pos, y, loo=True)); B.append(neighbour_encoding(ts, tr, gene, pos, y, loo=False))
        if a["sp"]: A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(ts, tr, D3, pos, y, loo=False))
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), y[tr])
        yp[ts] = m.predict(np.hstack(B))
    return arm, cv, s, sc(y, yp)

if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    res = Parallel(n_jobs=12)(delayed(run)(a, c, s) for a in ARMS for c in ("random", "paper") for s in seeds)
    out = {}
    for a, c, s, r in res: out.setdefault(f"{a}|{c}", []).append(r)
    json.dump(out, open(RESULTS_DIR / "realistic_scores.json", "w"))
    print("| arm | CV | macro-F1 | micro-F1 | NNE-F1 | LOF-F1 | GOF-F1 |\n|---|---|---|---|---|---|---|")
    for k, v in out.items():
        v = np.array(v); a, c = k.split("|")
        print(f"| {a} | {c} | {v[:,0].mean():.4f} ± {v[:,0].std():.3f} | {v[:,1].mean():.4f} | {v[:,3].mean():.3f} | {v[:,2].mean():.3f} | {v[:,4].mean():.3f} |")
