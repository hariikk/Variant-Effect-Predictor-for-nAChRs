"""Does cleaning the TRAINING labels help, measured on identical test rows?
Index space = plus5 (950 rows). Variants of the training labels: plus5 (original) | plus7 (12 label corrections) | plus8 (12 corrections + 91 rows dropped + 15 relabels).
Folds are drawn once over all 950 rows (random / paper-grouped / leave-one-subunit-out) and every variant sees the same folds; the TEST rows are the "core" = rows kept in plus8 whose label is the same in plus5,
so every variant is scored on the same rows with the same labels. Arms: full, full+provenance (ExtraTrees 500, balanced_subsample, leaf 2, in-fold neighbour blocks built from the variant's own training labels).
python -X utf8 scripts/cleaning_transfer.py [n_seeds] [n_jobs]   ->  results/cleaning_transfer.json"""
import sys, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef
from vep_nachr2.data.loader import make_paper_group_key
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
from vep_nachr2.features.provenance import provenance_columns
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 10; NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 14
df, X, y5, _ = load_plus("plus5"); N = len(y5); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus5.npy")
G = make_paper_group_key(df); PROV = provenance_columns(df.technique, df.pathology)
k = lambda d: (d.species.astype(str) + "|" + d.subunit + "|" + d.position.astype(int).astype(str) + "|" + d.wildtype_aa + "|" + d.variant_aa).values
idx5 = {s: i for i, s in enumerate(k(df))}
def labels_of(ver):
    d, _, y, _ = load_plus(ver); out = np.full(N, -1)
    for s, lab in zip(k(d), y): out[idx5[s]] = lab
    return out
Y = {"plus5 (original)": y5, "plus7 (12 corrections)": labels_of("plus7"), "plus8 (cleaned)": labels_of("plus8")}
keep = Y["plus8 (cleaned)"] >= 0; core = keep & (Y["plus8 (cleaned)"] == y5)
ARMS = {"full": 0, "full+provenance": 1}


def splits(cv, s):
    if cv == "random": return list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y5))
    if cv == "paper": return list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y5, G))
    return [(np.where(gene != g)[0], np.where(gene == g)[0]) for g in sorted(set(gene))]


def run(cv, s):
    pred = {(v, a): np.full(N, -1) for v in Y for a in ARMS}
    for tr, ts in splits(cv, s):
        tc = ts[core[ts]]
        if len(tc) == 0: continue
        for v, yv in Y.items():
            tv = tr[yv[tr] >= 0]
            sq_tr = neighbour_encoding(tv, tv, gene, pos, yv, loo=True); sq_te = neighbour_encoding(tc, tv, gene, pos, yv, loo=False)
            sp_tr = spatial_encoding(tv, tv, D3, pos, yv, loo=True); sp_te = spatial_encoding(tc, tv, D3, pos, yv, loo=False)
            for a, pv in ARMS.items():
                A = [X[tv], sq_tr, sp_tr] + ([PROV[tv]] if pv else []); B = [X[tc], sq_te, sp_te] + ([PROV[tc]] if pv else [])
                m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), yv[tv])
                pred[(v, a)][tc] = m.predict(np.hstack(B))
    res = {}
    for (v, a), yp in pred.items():
        m = yp >= 0; r = sc(y5[m], yp[m]); res[f"{v}|{a}"] = r + [float(matthews_corrcoef(y5[m], yp[m])), int(m.sum())]
    return cv, s, res


if __name__ == "__main__":
    print("plus5 rows", N, "| kept in plus8", int(keep.sum()), "| core test rows", int(core.sum()), flush=True)
    out = {}
    for cv, s, res in Parallel(n_jobs=NJ)(delayed(run)(cv, s) for cv in ("gene", "paper", "random") for s in range(NS)):
        for key, r in res.items(): out.setdefault(f"{cv}|{key}", []).append(r)
    json.dump(out, open(RESULTS_DIR / "cleaning_transfer.json", "w")); print("saved", flush=True)
    for kx, v in out.items(): print(kx, np.round(np.array(v).mean(0)[:2], 4))
