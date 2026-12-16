# -*- coding: utf-8 -*-
import json, glob, numpy as np, pandas as pd, nbformat
from vep_nachr2.stats import paired_greater
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells = [c for c in nb.cells if not (''.join(c.source).startswith("## Run 50") or ''.join(c.source).startswith("## Run 51"))]
# ---------------- Run 50: feature selection
fs = json.load(open("results/featsel_a.json")); fr = json.load(open("results/featsel_rfe_fresh.json"))
names = {"ET": "ExtraTrees", "LR": "Logistic regression", "CB": "CatBoost"}
rows = []
order = list(dict.fromkeys(k.split("|")[1] for k in fs))
for m in ("ET", "LR", "CB"):
    base = np.array(fs[f"{m}|none (82)"])
    for sel in order:
        r = np.array(fs[f"{m}|{sel}"]); d = r[:, 0].mean() - base[:, 0].mean(); p = paired_greater(r[:, 0], base[:, 0])[1] if sel != "none (82)" else float("nan")
        rows.append(f"| {names[m]} | {sel} | {r[:,5].mean():.0f} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,4].mean():.3f} | " + ("—" if sel == "none (82)" else f"{d:+.4f} (p={p:.3f})") + " |")
rrows = []
for m, nm in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")):
    base = np.array(fr[f"{m}|None"])
    for k in (None, 30, 40, 50, 60, 70):
        r = np.array(fr[f"{m}|{k}"]); d = r[:, 0].mean() - base[:, 0].mean(); p = paired_greater(r[:, 0], base[:, 0])[1] if k else float("nan")
        rrows.append(f"| {nm} | {'all 82' if k is None else 'RFE-LR k=' + str(k)} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,4].mean():.3f} | " + ("—" if k is None else f"{d:+.4f} (p={p:.3f})") + " |")
md50 = f"""## Run 50 — Feature-selection algorithms (standard CV)

Every selector is fitted **inside each training fold only** (so nothing from the test fold leaks into the choice), then the classifier is trained on the selected columns. Standard 5-fold stratified CV, 10 seeds (0–9), 763 deduplicated rows, the 82 baseline features, macro-F1 with micro-F1 beside it. k = number of kept features (mean over folds). Selectors: variance + correlation filter (|r| < 0.95), ANOVA-F, mutual information, mRMR, L1-logistic, RFE with logistic regression, stability selection (20 L1 bootstraps, kept in ≥ 60%), tree-importance, permutation-importance, Boruta-style shadow features.

### Table 1 — all selectors × three models (seeds 0–9)
| model | selector | k | macro-F1 | micro-F1 | F1 NNE | F1 GOF | Δ macro vs all 82 (paired p) |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

### Table 2 — replication of the only positive arm, RFE-LR, on fresh seeds 10–19
| model | features | macro-F1 | micro-F1 | F1 NNE | F1 GOF | Δ macro vs all 82 (paired p) |
|---|---|---:|---:|---:|---:|---|
{chr(10).join(rrows)}

Takeaway: for ExtraTrees 17 of the 19 selector arms lower macro-F1 (−0.002 to −0.052; mutual-information and mRMR with few features are the worst); the two RFE-LR arms are the only gains (+0.004, +0.008) and the larger one did **not** replicate on fresh seeds (k=50: +0.001, p=0.42; k=40: +0.003, p=0.03; k=30: −0.006). For logistic regression every selector lowers the score (−0.001 to −0.089). For CatBoost most arms are within ±0.01, mutual information / mRMR / stability selection lose 0.015–0.036, and two arms look positive on seeds 0–9 (tree-importance k=20 +0.007, p=0.014; RFE-LR k=50 +0.006, p=0.035) — two nominal hits among 19 comparisons, and RFE-LR k=50 is back to −0.001 on seeds 10–19. The one robust gain is for RandomForest: RFE-LR to 30–40 features lifts it by +0.016 to +0.017 macro-F1 on fresh seeds (p < 0.001), i.e. up to the level of CatBoost; with all 82 features ExtraTrees (0.658) is still better. Conclusion: ExtraTrees, CatBoost and logistic regression should keep all 82 features; only RandomForest profits from selection. Seed-to-seed shifts are ±0.01 (ExtraTrees baseline 0.646 on seeds 0–9, 0.658 on seeds 10–19), as large as most effects here.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md50))
# ---------------- Run 51: models
sm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/standard_models/paper_cv_summary*.csv"))]).drop_duplicates("model")
disp = {"logistic_regression": "Logistic regression", "svm_rbf": "SVM (RBF)", "svm_linear": "SVM (linear)", "random_forest": "Random forest", "extra_trees": "Extra trees", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "knn": "k-NN", "mlp": "MLP", "gaussian_nb": "Gaussian NB", "adaboost": "AdaBoost"}
sm["order"] = -sm.macro_f1_mean; sm = sm.sort_values("order")
lines = [f"| {disp[r.model]} | {r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f} | {r.micro_f1_mean:.4f} | {r.mcc_mean:.3f} | {r.balanced_accuracy_mean:.3f} | {r['f1_LOF_mean']:.3f} | {r['f1_No net effect_mean']:.3f} | {r['f1_GOF_mean']:.3f} |" for _, r in sm.iterrows()]
missing = [disp[m] for m in disp if m not in set(sm.model)]
fx = json.load(open("results/fixed_models_plus.json"))
names_fx = list(dict.fromkeys(k.split("|")[0] for k in fx))
frows = []
for nme in names_fx:
    o, p = np.array(fx[f"{nme}|orig"]), np.array(fx[f"{nme}|plus"])
    frows.append((p[:, 0].mean(), f"| {nme} | {o[:,0].mean():.4f} / {o[:,1].mean():.4f} | {p[:,0].mean():.4f} / {p[:,1].mean():.4f} | {p[:,5].mean():.4f} | {p[:,6].mean():.4f} | {p[:,2].mean():.3f} / {p[:,3].mean():.3f} / {p[:,4].mean():.3f} |"))
frows = [x[1] for x in sorted(frows, key=lambda t: -t[0])]
md51 = f"""## Run 51 — The 10 classical models + ExtraTrees + AdaBoost, standard CV

### Table 1 — official nested-CV pipeline (Optuna, 10 trials, 3 inner folds, 5 outer folds), 5 seeds, 763 rows
| model | macro-F1 (± SD over seeds) | micro-F1 | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}
{('Not finished when this table was generated: ' + ', '.join(missing) + '.') if missing else ''}

SVM (linear): the Optuna range of C was capped at 5 for this run (libsvm with probability=True needs hours at C=100); all other settings are the registry defaults. AdaBoost (SAMME over class-balanced depth-1…4 trees, Optuna over n_estimators / learning rate / depth) was added to the registry at the professor's suggestion; it matches CatBoost (0.627) and the other boosting libraries but is not better than ExtraTrees or RandomForest. The always-LOF baseline is macro 0.223 / micro 0.502.

### Table 2 — fixed regularised hyper-parameters (no tuning), 10 seeds, standard 5-fold CV; macro-F1 / micro-F1
Orig = the 763 original rows; plus = original + 147 verified new rows (pooled CV, scores over all rows); the last three columns split the plus score into original-only and new-only rows.
| model | orig | plus (all rows) | plus: original rows only | plus: new rows only (macro) | plus per-class F1 (LOF / NNE / GOF) |
|---|---|---|---:|---:|---|
{chr(10).join(frows)}

Takeaway: the three bagged/boosted tree families (ExtraTrees 0.643, XGBoost / LightGBM 0.63, RandomForest 0.63, CatBoost 0.625) sit well above everything else; the tuned and fixed numbers differ by at most 0.012 (ExtraTrees 0.655 tuned vs 0.643 fixed, the others within 0.01), so Optuna's tuning adds little. Linear/kernel models reach 0.56–0.59, MLP 0.59, k-NN 0.52 and Gaussian NB 0.41 (Gaussian NB assumes independent features, which the 82 correlated features violate). AdaBoost with fixed hyper-parameters (0.577) is worse than tuned AdaBoost (0.627), so its depth/learning rate matter. On the enlarged table the tree ensembles rise by 0.01–0.02 macro-F1 and the linear models fall by 0.02–0.03 (cause not investigated).
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md51)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells), missing)
