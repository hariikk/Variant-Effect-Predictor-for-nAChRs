"""Run XCV: in-fold label-noise handling (confident-learning style). Inside each training fold, out-of-fold class probabilities (inner 5-fold ExtraTrees on features + encoding) flag training rows whose given label has probability < tau;
these are dropped (or down-weighted) before the final model is fitted. Test rows are never touched.  Standard 5-fold CV, v3 table, 10 seeds, ET and RF with the Run 54 encoding.   python scripts/run_xcv_noise_filter.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
import run_xciii_more_models as R
df, X, y, is_new = load_plus("plus3"); R.y = y
def seed_run(mn, s, mode, tau):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xtr, Xte = np.hstack([X[tr], R.enc(tr, tr, True)]), np.hstack([X[te], R.enc(te, tr, False)]); ytr = y[tr]; w = np.ones(len(tr)); keep = np.ones(len(tr), bool)
        if mode != "none":
            P = np.zeros((len(tr), 3))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=s + 100).split(Xtr, ytr):
                P[b] = ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", random_state=s, n_jobs=1).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])
            pl = P[np.arange(len(tr)), ytr]
            if mode == "drop": keep = pl >= tau
            else: w = np.clip(pl, 0.05, 1) ** tau
        m = MODELS[mn](s).fit(Xtr[keep], ytr[keep], sample_weight=w[keep]); yp[te] = m.predict(Xte)
    return sc(y, yp)
ARMS = {"none": ("none", 0), "drop p<0.10": ("drop", 0.10), "drop p<0.20": ("drop", 0.20), "drop p<0.30": ("drop", 0.30), "weight p^1": ("weight", 1.0), "weight p^2": ("weight", 2.0)}
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for mn in ("ET", "RF"):
    for nm, (mode, tau) in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=nj)(delayed(seed_run)(mn, s, mode, tau) for s in range(10))
        print(f"{mn} {nm}: macro {np.mean(res[f'{mn}|{nm}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{nm}'],0)[1]:.4f}" + ("" if nm == "none" else "  | " + compare("vs none", res[f"{mn}|none"], res[f"{mn}|{nm}"])), flush=True)
(RESULTS_DIR / "noise_filter.json").write_text(json.dumps(res))
