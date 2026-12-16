"""Run LIV: fixed (un-tuned) hyper-parameter configs vs the nested-Optuna result, paper-grouped CV, macro-F1 (+micro).
Question: does inner-loop Optuna on 600 rows hurt? Same outer folds for every config (per seed).
python scripts/run_liv_fixed_hp.py --n-seeds 5 --family cb|rf"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=5); ap.add_argument("--njobs", type=int, default=3)
ap.add_argument("--family", default="cb"); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values; G = L.make_paper_group_key(df)
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
cfgs = {}
if a.family == "cb":
    for d in (3, 4, 6, 8):
        for it in (150, 300, 600):
            for cw in ("Balanced", "SqrtBalanced"):
                cfgs[f"cb d{d} it{it} {cw}"] = lambda s, d=d, it=it, cw=cw: CatBoostClassifier(iterations=it, depth=d, learning_rate=0.05, auto_class_weights=cw, verbose=0, random_seed=s, thread_count=a.njobs)
else:
    for msl in (1, 3, 5):
        for mf in ("sqrt", 0.5):
            cfgs[f"rf msl{msl} mf{mf}"] = lambda s, msl=msl, mf=mf: RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=msl, max_features=mf, n_jobs=a.njobs, random_state=s)
    cfgs["et msl1"] = lambda s: ExtraTreesClassifier(300, class_weight="balanced_subsample", n_jobs=a.njobs, random_state=s)
    cfgs["et msl3"] = lambda s: ExtraTreesClassifier(300, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s)
res = {}
for name, mk in cfgs.items():
    r = []
    for s in range(a.n_seeds):
        yt, yp = [], []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G):
            yt += list(y[te]); yp += list(np.asarray(mk(s).fit(X[tr], y[tr]).predict(X[te])).ravel())
        r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro")))
    res[name] = r; r = np.array(r)
    print(f"{name:32s} macro {r[:,0].mean():.4f} +- {r[:,0].std():.4f}  micro {r[:,1].mean():.4f}", flush=True)
(ROOT / "results" / f"fixed_hp_{a.family}.json").write_text(json.dumps(res))
