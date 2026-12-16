"""Run LXVIII: feature-SELECTION algorithms (fit on training folds only) vs all 82 features, STANDARD CV, 10 seeds.
Selectors: variance+correlation filter, ANOVA-F top-k, mutual-information top-k, mRMR, L1-logistic, RFE(LR), stability selection (L1 bootstraps),
tree-importance top-k, permutation-importance top-k, Boruta-style shadow features.  Models: ExtraTrees msl3, Logistic Regression (scaled), CatBoost d4.
python scripts/run_lxviii_featsel.py --n-seeds 10 --tag a"""
import sys, json, argparse, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.stats import paired_greater
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--tag", default=""); ap.add_argument("--models", nargs="+", default=["ET", "LR", "CB"])
ap.add_argument("--njobs", type=int, default=6); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
def et(s, n=300): return ExtraTreesClassifier(n, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=1, random_state=s)
def topk(score, k): return np.sort(np.argsort(-score)[:k])
def sel_none(Xt, yt, s): return np.arange(Xt.shape[1])
def sel_filter(Xt, yt, s):
    keep = np.where(Xt.std(0) > 1e-8)[0]; C = np.corrcoef(Xt[:, keep], rowvar=False); out = []
    for i in range(len(keep)):
        if all(abs(C[i, j]) < 0.95 for j in out): out.append(i)
    return keep[out]
def sel_f(k): return lambda Xt, yt, s: topk(np.nan_to_num(f_classif(Xt, yt)[0]), k)
def sel_mi(k): return lambda Xt, yt, s: topk(mutual_info_classif(Xt, yt, random_state=s), k)
def sel_mrmr(k):
    def f(Xt, yt, s):
        rel = mutual_info_classif(Xt, yt, random_state=s); C = np.abs(np.nan_to_num(np.corrcoef(Xt, rowvar=False))); chosen = [int(np.argmax(rel))]
        while len(chosen) < k:
            sc = rel - C[:, chosen].mean(1); sc[chosen] = -np.inf; chosen.append(int(np.argmax(sc)))
        return np.sort(chosen)
    return f
def sel_l1(Xt, yt, s):
    Z = StandardScaler().fit_transform(Xt); m = LogisticRegression(penalty="l1", C=0.05, solver="saga", max_iter=2000, class_weight="balanced", random_state=s).fit(Z, yt)
    imp = np.abs(m.coef_).max(0); return np.where(imp > 1e-6)[0] if (imp > 1e-6).sum() >= 5 else topk(imp, 5)
def sel_rfe(k): return lambda Xt, yt, s: np.where(RFE(LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"), n_features_to_select=k, step=4).fit(StandardScaler().fit_transform(Xt), yt).support_)[0]
def sel_stab(Xt, yt, s):
    rng = np.random.RandomState(s); cnt = np.zeros(Xt.shape[1])
    for b in range(20):
        i = rng.choice(len(yt), int(0.7 * len(yt)), replace=False); Z = StandardScaler().fit_transform(Xt[i])
        m = LogisticRegression(penalty="l1", C=0.05, solver="saga", max_iter=1000, class_weight="balanced", random_state=b).fit(Z, yt[i]); cnt += (np.abs(m.coef_).max(0) > 1e-6)
    keep = np.where(cnt / 20 >= 0.6)[0]; return keep if len(keep) >= 5 else topk(cnt, 5)
def sel_tree(k): return lambda Xt, yt, s: topk(et(s).fit(Xt, yt).feature_importances_, k)
def sel_perm(k):
    def f(Xt, yt, s):
        m = et(s).fit(Xt, yt); pi = permutation_importance(m, Xt, yt, n_repeats=3, random_state=s, scoring="f1_macro", n_jobs=1).importances_mean; return topk(pi, k)
    return f
def sel_boruta(Xt, yt, s, it=15):
    rng = np.random.RandomState(s); hits = np.zeros(Xt.shape[1])
    for t in range(it):
        sh = np.apply_along_axis(rng.permutation, 0, Xt); m = RandomForestClassifier(200, max_depth=6, class_weight="balanced_subsample", n_jobs=1, random_state=t).fit(np.hstack([Xt, sh]), yt)
        imp = m.feature_importances_; hits += imp[: Xt.shape[1]] > imp[Xt.shape[1]:].max()
    keep = np.where(hits >= it * 0.5)[0]; return keep if len(keep) >= 5 else topk(hits, 5)
SEL = {"none (82)": sel_none, "variance+corr<0.95": sel_filter, "ANOVA-F k=20": sel_f(20), "ANOVA-F k=40": sel_f(40), "ANOVA-F k=60": sel_f(60),
       "mutual-info k=20": sel_mi(20), "mutual-info k=40": sel_mi(40), "mutual-info k=60": sel_mi(60), "mRMR k=30": sel_mrmr(30), "mRMR k=50": sel_mrmr(50),
       "L1-logistic": sel_l1, "RFE-LR k=30": sel_rfe(30), "RFE-LR k=50": sel_rfe(50), "stability selection": sel_stab,
       "tree-importance k=20": sel_tree(20), "tree-importance k=40": sel_tree(40), "tree-importance k=60": sel_tree(60),
       "permutation k=30": sel_perm(30), "permutation k=50": sel_perm(50), "Boruta-style": sel_boruta}
def model(name, s):
    if name == "ET": return et(s, 500), False
    if name == "LR": return LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"), True
    return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1), False
def one_seed(s, mname, sname):
    yt_all, yp_all, nsel = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        idx = SEL[sname](X[tr], y[tr], s); nsel.append(len(idx)); m, scale = model(mname, s); A, B = X[tr][:, idx], X[te][:, idx]
        if scale: sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
        yt_all += list(y[te]); yp_all += list(m.fit(A, y[tr]).predict(B))
    return (f1_score(yt_all, yp_all, average="macro"), f1_score(yt_all, yp_all, average="micro"), *f1_score(yt_all, yp_all, average=None), float(np.mean(nsel)))
out = RESULTS_DIR / f"featsel{a.tag}.json"; res = json.loads(out.read_text()) if out.exists() else {}
for mname in a.models:
    for sname in SEL:
        key = f"{mname}|{sname}"
        if key in res: continue
        r = Parallel(n_jobs=a.njobs)(delayed(one_seed)(s, mname, sname) for s in range(a.n_seeds)); res[key] = r; r = np.array(r)
        b = np.array(res.get(f"{mname}|none (82)", r))[:, 0]; d = r[:, 0].mean() - b.mean(); p = paired_greater(r[:, 0], b)[1] if sname != "none (82)" else float("nan")
        print(f"{mname:3s} {sname:22s} k~{r[:,5].mean():5.1f} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f} d {d:+.4f} p {p:.3f}", flush=True)
        out.write_text(json.dumps(res))
