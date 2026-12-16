"""Run XCIII: 20+ additional model families on the v3 table (943 rows), standard 5-fold CV, 10 seeds, WITH and WITHOUT the in-fold positional encoding.
Fixed, reasonable hyper-parameters (no tuning). Reference arms: ET / RF / CB.   python scripts/run_xciii_more_models.py [n_jobs]"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.ensemble import BalancedBaggingClassifier, BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from exp_common_plus import *
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
def enc(qi, ti, loo, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
class Rotation:  # simple rotation forest: each tree sees PCA-rotated random feature subsets
    def __init__(s, seed, n=200): s.seed, s.n = seed, n
    def fit(s, X, y):
        rng = np.random.RandomState(s.seed); s.T = []; d = X.shape[1]; k = 8
        for _ in range(s.n):
            perm = rng.permutation(d); R = np.zeros((d, d))
            for g in np.array_split(perm, max(1, d // k)):
                bi = rng.choice(len(X), int(0.75 * len(X)), replace=False); p = PCA().fit(X[bi][:, g]); R[np.ix_(g, g[:p.components_.shape[0]])] = p.components_.T
            Xr = X @ R; t = DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced", random_state=rng.randint(1 << 30)).fit(Xr, y); s.T.append((R, t))
        return s
    def predict_proba(s, X): return np.mean([t.predict_proba(X @ R) for R, t in s.T], 0)
class SW:  # wraps an estimator so balanced sample weights are used when it has no class_weight
    def __init__(s, m): s.m = m
    def fit(s, X, y): s.m.fit(X, y, sample_weight=compute_sample_weight("balanced", y)); return s
    def predict_proba(s, X): return s.m.predict_proba(X)
class NB:  # neighbour-only baseline: argmax of the encoding fractions
    def fit(s, X, y): return s
    def predict_proba(s, X): return X[:, -7:-4]
def M(s):
    sc = lambda m: make_pipeline(RobustScaler(), m)
    return {
     "Extra trees (ref)": lambda: ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", random_state=s),
     "Random forest (ref)": lambda: RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", random_state=s),
     "CatBoost (ref)": lambda: __import__("catboost").CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1),
     "ET sqrt, leaf 1": lambda: ExtraTreesClassifier(500, min_samples_leaf=1, class_weight="balanced_subsample", random_state=s),
     "ET max_features 0.3": lambda: ExtraTreesClassifier(500, min_samples_leaf=3, max_features=0.3, class_weight="balanced_subsample", random_state=s),
     "ET bootstrap": lambda: ExtraTreesClassifier(500, min_samples_leaf=3, bootstrap=True, class_weight="balanced_subsample", random_state=s),
     "ET 2000 trees": lambda: ExtraTreesClassifier(2000, min_samples_leaf=3, class_weight="balanced_subsample", random_state=s),
     "Single decision tree": lambda: DecisionTreeClassifier(min_samples_leaf=5, class_weight="balanced", random_state=s),
     "Single extra-tree": lambda: ExtraTreeClassifier(min_samples_leaf=5, class_weight="balanced", random_state=s),
     "Bagged decision trees": lambda: BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced"), 300, random_state=s),
     "Balanced random forest": lambda: BalancedRandomForestClassifier(500, min_samples_leaf=2, random_state=s, replacement=True, sampling_strategy="all", bootstrap=True),
     "Balanced bagging": lambda: BalancedBaggingClassifier(DecisionTreeClassifier(min_samples_leaf=3), 200, random_state=s),
     "EasyEnsemble": lambda: EasyEnsembleClassifier(30, random_state=s),
     "RUSBoost": lambda: RUSBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3), n_estimators=100, learning_rate=0.5, random_state=s),
     "Gradient boosting (sklearn)": lambda: SW(GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, max_features=0.5, random_state=s)),
     "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=8, l2_regularization=1.0, class_weight="balanced", random_state=s),
     "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=4, min_child_samples=8, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, class_weight="balanced", verbose=-1, n_jobs=1, random_state=s),
     "XGBoost (balanced weights)": lambda: SW(XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, random_state=s, verbosity=0)),
     "XGBoost random-forest mode": lambda: SW(XGBClassifier(n_estimators=300, learning_rate=1.0, max_depth=6, subsample=0.63, colsample_bynode=0.3, num_parallel_tree=1, n_jobs=1, random_state=s, verbosity=0)),
     "Explainable boosting (EBM)": lambda: SW(ExplainableBoostingClassifier(interactions=0, max_rounds=300, outer_bags=4, random_state=s, n_jobs=1)),
     "Rotation forest": lambda: Rotation(s, 150),
     "LDA (shrinkage)": lambda: sc(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
     "QDA (reg 0.8)": lambda: sc(QuadraticDiscriminantAnalysis(reg_param=0.8)),
     "Ridge classifier": lambda: SW(sc(RidgeClassifier(alpha=30.0))) if False else sc(RidgeClassifier(alpha=30.0, class_weight="balanced")),
     "SGD elastic-net logistic": lambda: sc(SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=0.01, l1_ratio=0.3, class_weight="balanced", max_iter=2000, random_state=s)),
     "Linear SVC": lambda: sc(LinearSVC(C=0.02, class_weight="balanced", max_iter=20000)),
     "SVM RBF C=3": lambda: sc(SVC(C=3.0, gamma="scale", class_weight="balanced", probability=False)),
     "Nearest centroid": lambda: sc(NearestCentroid()),
     "k-NN k=5": lambda: sc(KNeighborsClassifier(5, weights="distance")),
     "Gaussian process (RBF)": lambda: sc(GaussianProcessClassifier(1.0 * RBF(10.0), random_state=s, n_restarts_optimizer=0)),
     "MLP 2x64": lambda: sc(MLPClassifier((64, 64), alpha=3e-2, max_iter=600, early_stopping=False, random_state=s)),
     "Neighbour-only baseline (encoding argmax)": lambda: NB(),
    }
def run(name, s, use_enc):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        if name.startswith("Neighbour-only"):
            if not use_enc: return None
            yp[te] = enc(te, tr, False)[:, :3].argmax(1); continue
        Xtr, Xte = (np.hstack([X[tr], enc(tr, tr, True)]), np.hstack([X[te], enc(te, tr, False)])) if use_enc else (X[tr], X[te])
        m = M(s)[name]()
        try:
            if isinstance(m, (Rotation, SW)): m.fit(Xtr, y[tr]); p = m.predict_proba(Xte); yp[te] = p.argmax(1)
            else: m.fit(Xtr, y[tr]); yp[te] = np.asarray(m.predict(Xte)).ravel()
        except Exception as e:
            return ("ERR", f"{type(e).__name__}: {str(e)[:120]}")
    return sc(y, yp)
if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 8; names = list(M(0).keys()); res = {}
    for nm in names:
        for use_enc in (False, True):
            t = time.time(); out = Parallel(n_jobs=nj)(delayed(run)(nm, s, use_enc) for s in range(10))
            if out[0] is None: continue
            if isinstance(out[0], tuple): print(f"{nm} {'enc' if use_enc else 'base'}: {out[0]}", flush=True); res[f"{nm}|{use_enc}"] = None; continue
            a = np.array(out); res[f"{nm}|{use_enc}"] = a.tolist()
            print(f"{nm:44s} {'enc ' if use_enc else 'base'} macro {a[:,0].mean():.4f} micro {a[:,1].mean():.4f} | F1 {a[:,2].mean():.3f}/{a[:,3].mean():.3f}/{a[:,4].mean():.3f} | {time.time()-t:.0f}s", flush=True)
            (RESULTS_DIR / "more_models_plus3.json").write_text(json.dumps(res))
