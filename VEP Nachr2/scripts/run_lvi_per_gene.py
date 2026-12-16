"""Run LVI: per-gene report (type-2 / gene-level circularity check, Livesey et al.) for the ensemble under paper-grouped CV.
For every gene: n, class mix, accuracy of the model vs accuracy of 'always the gene's majority class (from training rows)',
and a within-gene one-vs-rest AUC for the three classes (probability-based, so threshold-free).
python scripts/run_lvi_per_gene.py --n-seeds 5"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=5); ap.add_argument("--njobs", type=int, default=3); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values; G = L.make_paper_group_key(df); gene = df.subunit.values
def ens(s):
    return [CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=a.njobs),
            ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s),
            RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=5, n_jobs=a.njobs, random_state=s)]
P = np.zeros((a.n_seeds, len(y), 3)); GM = np.zeros((a.n_seeds, len(y)), int)
for s in range(a.n_seeds):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G):
        ms = ens(s); [m.fit(X[tr], y[tr]) for m in ms]
        P[s, te] = np.mean([m.predict_proba(X[te]) for m in ms], axis=0)
        for g in np.unique(gene[te]):
            tg = tr[gene[tr] == g]; maj = np.bincount(y[tg], minlength=3).argmax() if len(tg) else 0
            GM[s, te[gene[te] == g]] = maj
rows = []
for g in sorted(set(gene)):
    i = np.where(gene == g)[0]
    acc = np.mean([(P[s, i].argmax(1) == y[i]).mean() for s in range(a.n_seeds)])
    gacc = np.mean([(GM[s, i] == y[i]).mean() for s in range(a.n_seeds)])
    aucs = {}
    for c, nm in enumerate(["LOF", "NNE", "GOF"]):
        if 0 < (y[i] == c).sum() < len(i):
            aucs[nm] = np.mean([roc_auc_score(y[i] == c, P[s, i, c]) for s in range(a.n_seeds)])
    rows.append(dict(gene=g, n=len(i), LOF=(y[i] == 0).sum(), NNE=(y[i] == 1).sum(), GOF=(y[i] == 2).sum(), acc=acc, gene_majority_acc=gacc,
                     **{f"AUC_{k}": v for k, v in aucs.items()}))
r = pd.DataFrame(rows); pd.set_option("display.width", 200); print(r.round(3).to_string(index=False))
r.to_csv(ROOT / "results" / "per_gene_ens_paper.csv", index=False)
