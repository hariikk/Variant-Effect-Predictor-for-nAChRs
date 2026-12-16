"""Run LXXXIII: soft-vote ensembles on top of the positional encoding (Run 54 recipe), standard CV, 10 seeds, original 763 and plus 910; includes logistic regression for diversity.   python scripts/run_lxxxiii_ensembles_enc.py"""
import sys, json, warnings, itertools
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.stats import paired_greater
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus/final_mapped.xlsx")); df = df.reset_index(drop=True)
is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values; X = np.load(RESULTS_DIR / "plus_X.npz")["X"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
def probs(name, s, Xtr, ytr, Xte):
    if name == "ET": m = ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s).fit(Xtr, ytr)
    elif name == "RF": m = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s).fit(Xtr, ytr)
    elif name == "XGB": m = XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, random_state=s, verbosity=0).fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    elif name == "LGBM": m = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=4, min_child_samples=8, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, class_weight="balanced", verbose=-1, n_jobs=1, random_state=s).fit(Xtr, ytr)
    elif name == "LR": m = make_pipeline(RobustScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")).fit(Xtr, ytr)
    else: m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1).fit(Xtr, ytr)
    return m.predict_proba(Xte)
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
NAMES = ["ET", "RF", "XGB", "LGBM", "CB", "LR"]
COMBOS = [("ET",), ("ET", "RF"), ("ET", "LR"), ("ET", "CB"), ("ET", "RF", "LR"), ("ET", "CB", "LR"), ("ET", "XGB", "CB"), ("ET", "RF", "CB", "LR"), ("ET", "RF", "XGB", "LGBM", "CB", "LR")]
def one(s, subset):
    idx = np.where(~is_new)[0] if subset == "orig" else np.arange(len(df)); P = {n: np.zeros((len(idx), 3)) for n in NAMES}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx]):
        tri, tei = idx[tr], idx[te]; Xtr, Xte = np.hstack([X[tri], enc(tri, tri, True)]), np.hstack([X[tei], enc(tei, tri, False)])
        for n in NAMES: P[n][te] = probs(n, s, Xtr, y[tri], Xte)
    yt = y[idx]; out = {}
    for c in COMBOS:
        yp = np.mean([P[n] for n in c], 0).argmax(1); out["+".join(c)] = [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)]
    return out
res = {}
for subset in ("orig", "plus"):
    rr = Parallel(n_jobs=8)(delayed(one)(s, subset) for s in range(10))
    for c in COMBOS:
        k = "+".join(c); r = np.array([x[k] for x in rr]); res[f"{k}|{subset}"] = r.tolist()
        b = np.array([x["ET"] for x in rr])[:, 0]; d = r[:, 0].mean() - b.mean(); p = paired_greater(r[:, 0], b)[1] if k != "ET" else float("nan")
        print(f"{subset:5s} {k:22s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f} vs ET {d:+.4f} (p={p:.3f})", flush=True)
(RESULTS_DIR / "ensembles_enc.json").write_text(json.dumps(res))
