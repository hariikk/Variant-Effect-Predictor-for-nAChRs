"""Current-results table: final ExtraTrees (500, balanced_subsample, min_samples_leaf=2) under three CV protocols.
  random  = stratified 5-fold            (seeds vary the split)
  paper   = StratifiedGroupKFold on make_paper_group_key (PMID + variant-key components; seeds vary the split)
  gene    = leave-one-subunit-out        (split fixed; seeds vary the model)
Arms: base82 | +seq neighbours (Run 54) | full = +3-D neighbours (Run 66) | full + provenance (Run 67, 5 label-free columns).
Per-seed (macro, micro, F1-LOF, F1-NNE, F1-GOF) are saved so paired p-values can be recomputed.
python -X utf8 scripts/current_results_table.py <version: plus3|plus5> [n_seeds] [n_jobs]"""
import sys, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from vep_nachr2.data.loader import make_paper_group_key
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
from vep_nachr2.features.provenance import provenance_columns

VER = sys.argv[1] if len(sys.argv) > 1 else "plus3"
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
NJ = int(sys.argv[3]) if len(sys.argv) > 3 else 6
df, X, y, _ = load_plus(VER)
gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / f"d3_{VER}.npy")
G = make_paper_group_key(df)
PROV = provenance_columns(df.technique, df.pathology)
ARMS = {"base82": (0, 0, 0), "base82+seq": (1, 0, 0), "full": (1, 1, 0), "full+provenance": (1, 1, 1)}


def splits(cv, s):
    if cv == "random": return list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
    if cv == "paper": return list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G))
    return [(np.where(gene != g)[0], np.where(gene == g)[0]) for g in sorted(set(gene))]


def run(arm, cv, s):
    seq, sp, pv = ARMS[arm]; yp = np.zeros(len(y), int)
    for tr, ts in splits(cv, s):
        A, B = [X[tr]], [X[ts]]
        if seq: A.append(neighbour_encoding(tr, tr, gene, pos, y, loo=True)); B.append(neighbour_encoding(ts, tr, gene, pos, y, loo=False))
        if sp: A.append(spatial_encoding(tr, tr, D3, pos, y, loo=True)); B.append(spatial_encoding(ts, tr, D3, pos, y, loo=False))
        if pv: A.append(PROV[tr]); B.append(PROV[ts])
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), y[tr])
        yp[ts] = m.predict(np.hstack(B))
    return arm, cv, s, sc(y, yp)


if __name__ == "__main__":
    print(VER, "rows", len(y), "paper groups", len(set(G)), flush=True)
    res = Parallel(n_jobs=NJ)(delayed(run)(a, c, s) for c in ("random", "paper", "gene") for a in ARMS for s in range(NS))
    out = {}
    for a, c, s, r in res: out.setdefault(f"{a}|{c}", []).append(r)
    json.dump(out, open(RESULTS_DIR / f"current_results_{VER}.json", "w"))
    for k, v in out.items(): v = np.array(v); print(k, np.round(v.mean(0), 4))
