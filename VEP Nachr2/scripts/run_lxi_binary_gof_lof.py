"""Run LXI: binary GOF-vs-LOF (NNE rows removed) with fixed ExtraTrees - literature-comparable metrics (AUROC, balanced accuracy, MCC, F1).
Also: 3-class model scored on the same effect rows via P(GOF)/(P(GOF)+P(LOF)). paper / standard / subunit CV, 10 seeds."""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, matthews_corrcoef, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=6, random_state=s)
eff = y != 1; out = {}
for mode in ("paper", "subunit", "standard"):
    rows = {"binary": [], "3class->binary": []}
    for s in range(10):
        # (a) binary model on effect rows only
        Xe, ye = X[eff], (y[eff] == 2).astype(int); Ge = None if mode == "standard" else G[mode][eff]
        sp = StratifiedKFold(5, shuffle=True, random_state=s).split(Xe, ye) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xe, ye, Ge)
        pt, yt = [], []
        for tr, te in sp: pt += list(mk(s).fit(Xe[tr], ye[tr]).predict_proba(Xe[te])[:, 1]); yt += list(ye[te])
        pt, yt = np.array(pt), np.array(yt); pr = (pt > 0.5).astype(int)
        rows["binary"].append((roc_auc_score(yt, pt), balanced_accuracy_score(yt, pr), matthews_corrcoef(yt, pr), f1_score(yt, pr, average="macro")))
        # (b) 3-class model, evaluated on effect rows of the same outer test folds
        sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode])
        pt, yt = [], []
        for tr, te in sp:
            P = mk(s).fit(X[tr], y[tr]).predict_proba(X[te]); m = y[te] != 1
            pt += list(P[m, 2] / (P[m, 0] + P[m, 2] + 1e-9)); yt += list((y[te][m] == 2).astype(int))
        pt, yt = np.array(pt), np.array(yt); pr = (pt > 0.5).astype(int)
        rows["3class->binary"].append((roc_auc_score(yt, pt), balanced_accuracy_score(yt, pr), matthews_corrcoef(yt, pr), f1_score(yt, pr, average="macro")))
    for k, v in rows.items():
        v = np.array(v); out[f"{mode}|{k}"] = v.tolist()
        print(f"{mode:8s} {k:15s} AUROC {v[:,0].mean():.3f} balAcc {v[:,1].mean():.3f} MCC {v[:,2].mean():.3f} macroF1 {v[:,3].mean():.3f}", flush=True)
(ROOT / "results" / "binary_gof_lof.json").write_text(json.dumps(out))
