"""Run LXVIII-b: replicate of the only positive feature-selection result (RFE with logistic regression, fit inside every training fold) on FRESH seeds 10-19,
for k in {30,40,50,60,70}, ExtraTrees / RandomForest / CatBoost, standard CV.   python scripts/run_lxviii_b_rfe.py"""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.stats import paired_greater
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
M = {"ET": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=1, random_state=s),
     "RF": lambda s: RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=1, random_state=s),
     "CB": lambda s: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1)}
def sel(Xt, yt, k):
    if k is None: return np.arange(Xt.shape[1])
    return np.where(RFE(LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"), n_features_to_select=k, step=4).fit(StandardScaler().fit_transform(Xt), yt).support_)[0]
def run(s, mn, k):
    yt, yp = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        idx = sel(X[tr], y[tr], k); yt += list(y[te]); yp += list(M[mn](s).fit(X[tr][:, idx], y[tr]).predict(X[te][:, idx]))
    return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)]
res = {}
for mn in ("ET", "RF", "CB"):
    for k in (None, 30, 40, 50, 60, 70):
        r = np.array(Parallel(n_jobs=6)(delayed(run)(s, mn, k) for s in range(10, 20))); res[f"{mn}|{k}"] = r.tolist()
        b = np.array(res[f"{mn}|None"])[:, 0]; d = r[:, 0].mean() - b.mean(); p = paired_greater(r[:, 0], b)[1] if k else float("nan")
        print(f"{mn} k={k}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f} d {d:+.4f} p {p:.3f}", flush=True)
        (RESULTS_DIR / "featsel_rfe_fresh.json").write_text(json.dumps(res))
