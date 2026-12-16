"""Run LVIII: model-family sweep with fixed regularised defaults (no HP tuning) on the 82-feature set, paper & subunit & standard CV.
python scripts/run_lviii_families.py --n-seeds 5 --part k/N"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=5); ap.add_argument("--njobs", type=int, default=2)
ap.add_argument("--modes", nargs="+", default=["paper", "subunit", "standard"]); ap.add_argument("--part", default="0/1"); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
class XGBW:
    def __init__(self, s): self.m = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, min_child_weight=3, reg_lambda=5, n_jobs=a.njobs, random_state=s, verbosity=0)
    def fit(self, X, y): self.m.fit(X, y, sample_weight=compute_sample_weight("balanced", y)); return self
    def predict(self, X): return self.m.predict(X)
F = {
 "ET msl3 (ref)": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s),
 "ET msl3 mf0.3": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, max_features=0.3, n_jobs=a.njobs, random_state=s),
 "ET msl3 1500 trees": lambda s: ExtraTreesClassifier(1500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s),
 "ET msl2": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=a.njobs, random_state=s),
 "ET msl5": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=5, n_jobs=a.njobs, random_state=s),
 "LogReg C0.05 bal": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000)),
 "LogReg C0.5 bal": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)),
 "SVM-RBF C1 bal": lambda s: make_pipeline(StandardScaler(), SVC(C=1, class_weight="balanced")),
 "SVM-RBF C5 bal": lambda s: make_pipeline(StandardScaler(), SVC(C=5, class_weight="balanced")),
 "kNN k15 dist": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(15, weights="distance")),
 "MLP 32 a1e-2": lambda s: make_pipeline(StandardScaler(), MLPClassifier((32,), alpha=1e-2, max_iter=500, random_state=s)),
 "LightGBM reg bal": lambda s: LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, class_weight="balanced", n_jobs=a.njobs, random_state=s, verbose=-1),
 "XGB reg bal": XGBW,
 "HistGB reg bal": lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=5.0, class_weight="balanced", random_state=s),
}
k0, n0 = (int(v) for v in a.part.split("/")); out = {}
for mode in a.modes:
    for i, (name, mk) in enumerate(F.items()):
        if i % n0 != k0: continue
        r = []
        for s in range(a.n_seeds):
            sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode])
            yt, yp = [], []
            for tr, te in sp: yt += list(y[te]); yp += list(np.asarray(mk(s).fit(X[tr], y[tr]).predict(X[te])).ravel())
            r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro")))
        r = np.array(r); out[f"{mode}|{name}"] = r.tolist()
        print(f"{mode:8s} {name:22s} macro {r[:,0].mean():.4f} +- {r[:,0].std():.4f} micro {r[:,1].mean():.4f}", flush=True)
(ROOT / "results" / f"families_p{k0}of{n0}.json").write_text(json.dumps(out))
