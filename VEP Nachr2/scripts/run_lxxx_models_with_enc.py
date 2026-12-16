"""Run LXXX: all 12 fixed-parameter models WITH vs WITHOUT the in-fold positional target encoding (same-gene class fractions within +-5 residues + distance to the nearest labelled variant of each class).
Standard 5-fold CV, 10 seeds, original 763 and plus 910.   python scripts/run_lxxx_models_with_enc.py"""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from run_family_and_go import full_features
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus/final_mapped.xlsx")); df = df.reset_index(drop=True)
is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values
cache = RESULTS_DIR / "plus_X.npz"
X = np.load(cache)["X"] if cache.exists() and np.load(cache)["X"].shape[0] == len(df) else full_features(df); np.savez(cache, X=X)
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
print("rows", len(df), "new", int(is_new.sum()), flush=True)
def models(s):
    return {
     "Logistic regression": lambda: make_pipeline(RobustScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
     "SVM (RBF)": lambda: make_pipeline(RobustScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced")),
     "SVM (linear)": lambda: make_pipeline(RobustScaler(), SVC(kernel="linear", C=0.05, class_weight="balanced")),
     "Random forest": lambda: RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s),
     "Extra trees": lambda: ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s),
     "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=4, min_child_samples=8, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, class_weight="balanced", verbose=-1, n_jobs=1, random_state=s),
     "XGBoost": lambda: XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, random_state=s, verbosity=0),
     "CatBoost": lambda: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1),
     "k-NN": lambda: make_pipeline(RobustScaler(), KNeighborsClassifier(15, weights="distance")),
     "MLP": lambda: make_pipeline(RobustScaler(), MLPClassifier((32,), alpha=1e-2, max_iter=800, random_state=s)),
     "Gaussian NB": lambda: make_pipeline(RobustScaler(), GaussianNB()),
     "AdaBoost (depth-2 trees)": lambda: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=s), n_estimators=200, learning_rate=0.3, random_state=s),
    }
from vep_nachr2.stats import paired_greater
gene = df.subunit.values; pos = df.position.values.astype(float)
def enc(qi, ti, loo, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def fit_predict(name, s, Xtr, ytr, Xte):
    m = models(s)[name]()
    if name == "XGBoost": m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else: m.fit(Xtr, ytr)
    return m.predict(Xte)
def one(name, s, subset, use_enc):
    idx = np.where(~is_new)[0] if subset == "orig" else np.arange(len(df)); yt, yp = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx]):
        tr, te = idx[tr], idx[te]
        Xtr, Xte = (np.hstack([X[tr], enc(tr, tr, True)]), np.hstack([X[te], enc(te, tr, False)])) if use_enc else (X[tr], X[te])
        yt += list(y[te]); yp += list(fit_predict(name, s, Xtr, y[tr], Xte))
    return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)]
res = {}
for name in models(0):
    for subset in ("orig", "plus"):
        r0 = np.array(Parallel(n_jobs=8)(delayed(one)(name, s, subset, False) for s in range(10))); r1 = np.array(Parallel(n_jobs=8)(delayed(one)(name, s, subset, True) for s in range(10)))
        res[f"{name}|{subset}|base"] = r0.tolist(); res[f"{name}|{subset}|enc"] = r1.tolist()
        d = r1[:, 0].mean() - r0[:, 0].mean(); p = paired_greater(r1[:, 0], r0[:, 0])[1]
        print(f"{name:26s} {subset:5s} base {r0[:,0].mean():.4f}/{r0[:,1].mean():.4f} | +enc {r1[:,0].mean():.4f}/{r1[:,1].mean():.4f} | d {d:+.4f} p {p:.3f} | F1 L/N/G {r1[:,2].mean():.3f}/{r1[:,3].mean():.3f}/{r1[:,4].mean():.3f}", flush=True)
        (RESULTS_DIR / "models_with_enc.json").write_text(json.dumps(res))
