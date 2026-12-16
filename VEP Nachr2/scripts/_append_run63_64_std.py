# -*- coding: utf-8 -*-
import json, numpy as np, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
R = json.load(open("results/more_models_plus3.json")); E = json.load(open("results/enc_extras.json")); N = json.load(open("results/noise_filter.json")); TK = json.load(open("results/tuned_kernel_nn.json"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not (''.join(c.source).startswith("## Run 63 ") or ''.join(c.source).startswith("## Run 64 "))]
g = lambda n, e: (np.array(R[f"{n}|{e}"]) if R.get(f"{n}|{e}") is not None else None)
et = g("Extra trees (ref)", True)
FAM = {"Extra trees (ref)": "tree ensemble (randomised)", "ET sqrt, leaf 1": "ExtraTrees variant", "ET 2000 trees": "ExtraTrees variant", "ET max_features 0.3": "ExtraTrees variant", "ET bootstrap": "ExtraTrees variant",
       "Random forest (ref)": "tree ensemble (bagging)", "Balanced random forest": "tree ensemble (bagging)", "Bagged decision trees": "tree ensemble (bagging)", "Balanced bagging": "tree ensemble (bagging)", "Rotation forest": "tree ensemble (bagging)",
       "CatBoost (ref)": "gradient boosting", "XGBoost (balanced weights)": "gradient boosting", "LightGBM": "gradient boosting", "HistGradientBoosting": "gradient boosting", "Gradient boosting (sklearn)": "gradient boosting", "XGBoost random-forest mode": "gradient boosting",
       "EasyEnsemble": "boosting with under-sampling", "RUSBoost": "boosting with under-sampling", "Explainable boosting (EBM)": "additive model (boosted shape functions)",
       "MLP 2x64": "neural network", "SVM RBF C=3": "kernel method", "Gaussian process (RBF)": "kernel method", "k-NN k=5": "distance based", "Nearest centroid": "distance based",
       "LDA (shrinkage)": "linear / discriminant", "QDA (reg 0.8)": "linear / discriminant", "Ridge classifier": "linear / discriminant", "SGD elastic-net logistic": "linear / discriminant", "Linear SVC": "linear / discriminant",
       "Single decision tree": "single tree", "Single extra-tree": "single tree"}
rows = []
for n in FAM:
    a, b = g(n, True), g(n, False)
    if a is None: continue
    p_et = "—" if n == "Extra trees (ref)" else f"{paired_greater(et[:,0], a[:,0])[1]:.3f}"
    dif = f"{a[:,0].mean()-b[:,0].mean():+.3f}" if b is not None else "—"
    rows.append((a[:, 0].mean(), f"| {n.replace(' (ref)', '')} | {FAM[n]} | {b[:,0].mean():.3f} / {b[:,1].mean():.3f} | {a[:,0].mean():.3f} / {a[:,1].mean():.3f} | {dif} | {a[:,2].mean():.2f} / {a[:,3].mean():.2f} / {a[:,4].mean():.2f} | {p_et} |"))
nbm = g("Neighbour-only baseline (encoding argmax)", True)
rows.append((nbm[:, 0].mean(), f"| Neighbour vote only (argmax of the encoding, no other features) | baseline | — | {nbm[:,0].mean():.3f} / {nbm[:,1].mean():.3f} | — | {nbm[:,2].mean():.2f} / {nbm[:,3].mean():.2f} / {nbm[:,4].mean():.2f} | {paired_greater(et[:,0], nbm[:,0])[1]:.3f} |"))
rows.sort(key=lambda r: -r[0]); tab = "\n".join(r[1] for r in rows)
md63 = f"""## Run 63 — Thirty-one more model configurations, and what ExtraTrees actually is

**Setup.** v3 table (943 rows), standard stratified 5-fold CV, 10 seeds, every model with fixed, sensible hyper-parameters (no tuning), each fitted once on the 82 original features ("without") and once with the seven in-fold positional-encoding features of Run 54 ("with"). Cells are macro-F1 / micro-F1; the last column is the one-sided paired p (over seeds) for "ExtraTrees with the encoding is better than this model with the encoding". Always-LOF scores 0.223 / 0.502.

**What ExtraTrees is.** ExtraTrees ("extremely randomised trees", Geurts, Ernst & Wehenkel 2006) is not a new model: it is a close sibling of the random forest that has been in scikit-learn for more than a decade. A random forest trains each tree on a bootstrap resample and, at every split, searches for the *best* cut-point of each candidate feature. ExtraTrees trains each tree on the full training set and draws the cut-point of every candidate feature *at random*, keeping only the best of those random cuts. The extra randomness makes each tree weaker but the average of many trees smoother, which lowers the variance of the model. With only 943 rows, 82 correlated features and labels that are partly noisy, variance is the main problem, so this smoother model generalises better than the random forest (+0.011 here) and than gradient boosting, which fits the training labels more aggressively (CatBoost, XGBoost, LightGBM and HistGradientBoosting are 0.012–0.018 behind, scikit-learn GradientBoosting 0.024). The boosting libraries were used with fixed conservative settings; heavy tuning of them was tried in Runs 51 and 62 and did not close the gap.

| model | family | without encoding (macro / micro) | with encoding (macro / micro) | change from encoding | F1 LOF / NNE / GOF (with) | p, ExtraTrees better |
|---|---|---|---|---:|---|---:|
{tab}

**Reading.** (1) 26 of the 31 model configurations gain significantly from the encoding (paired p < 0.05); the exceptions are bagged decision trees (−0.003), balanced bagging (0.000), HistGradientBoosting (+0.003), a single extra-tree (+0.004) and ExtraTrees with max_features 0.3 (+0.006, p = 0.06). (2) None beats ExtraTrees: every non-ExtraTrees model, whether tree ensemble, boosting, kernel method, linear model or neural network, is significantly behind (p ≤ 0.003). Within the ExtraTrees family, bootstrap sampling is worse (p = 0.04), max_features 0.3 is equal (p = 0.43), and 2000 trees (0.684, p = 0.03) and leaf size 1 (0.687, p = 0.04) are nominally better; the leaf-size gain did not hold on the 910-row table in Run 62, and 2000 trees only reduces seed noise, so the default (500 trees, leaf 3) stays. (3) The neighbour vote alone, with no sequence, physico-chemical, structural or gating features at all, already reaches 0.552 / 0.616, far above always-LOF (0.223 / 0.502); the 82 features alone give 0.666 / 0.689 and the two together 0.682 / 0.705, so the two sources of information are largely complementary. (4) Simple models profit most from the encoding (linear SVC +0.071, ridge +0.072, SGD logistic +0.070, LDA +0.061, EBM +0.050), the strongest tree models least (ExtraTrees +0.016, RandomForest +0.018).
"""
tk = []
for nm, lab in (("Logistic regression (tuned C)", "logistic regression, C tuned by inner 3-fold CV"), ("SVM RBF (tuned C, gamma)", "RBF-SVM, C and gamma tuned by inner 3-fold CV (20 settings)"), ("Bagged MLP x15", "bagged ensemble of 15 two-layer MLPs (64, 64; weight decay 0.1; bootstrap)")):
    a = np.array(TK[nm]); tk.append(f"{lab}: {a[:,0].mean():.3f} / {a[:,1].mean():.3f} (ExtraTrees better, p = {paired_greater(et[:,0], a[:,0])[1]:.3f})")
md63 += "\n**Giving the non-tree families a fair chance** (with the encoding, 10 seeds): " + "; ".join(tk) + ". Tuning does not lift logistic regression or the SVM above their untuned counterparts in the table (SGD logistic 0.632, RBF-SVM 0.615); bagging lifts the MLP from 0.628 to 0.654; none comes near ExtraTrees."+"\n"
def ep(mn, nm): a = np.array(E[f"{mn}|{nm}"]); return a[:, 0].mean(), a[:, 1].mean(), a
er = []
for nm, lab in (("enc+twin", "labels of the same variant in another species (twin)"), ("enc+species-split", "neighbour fractions split into same-species / other-species"), ("enc+mt-class", "neighbours restricted to the same chemical class of substituted amino acid (±8)"), ("enc+helix", "neighbours at helix- and strand-periodic offsets (3, 4, 7 and 2)"), ("enc+pos0", "other substitutions at exactly the same position"), ("enc+all extras", "all five extras together")):
    cells = []
    for mn in ("ET", "RF", "CB"):
        a, b = np.array(E[f"{mn}|{nm}"]), np.array(E[f"{mn}|enc"]); d = a[:, 0].mean() - b[:, 0].mean(); cells.append(f"{a[:,0].mean():.4f} ({d:+.4f}, p={paired_greater(a[:,0], b[:,0])[1]:.2f})")
    er.append(f"| {lab} | " + " | ".join(cells) + " |")
base = " | ".join(f"{np.array(E[f'{m}|enc'])[:,0].mean():.4f}" for m in ("ET", "RF", "CB"))
nr = []
for nm, lab in (("drop p<0.10", "drop training rows whose own label has out-of-fold probability < 0.10"), ("drop p<0.20", "… < 0.20"), ("drop p<0.30", "… < 0.30"), ("weight p^1", "weight training rows by that probability"), ("weight p^2", "weight by the probability squared")):
    cells = []
    for mn in ("ET", "RF"):
        a, b = np.array(N[f"{mn}|{nm}"]), np.array(N[f"{mn}|none"]); cells.append(f"{a[:,0].mean():.4f} ({a[:,0].mean()-b[:,0].mean():+.4f}, p={paired_greater(a[:,0], b[:,0])[1]:.2f})")
    nr.append(f"| {lab} | " + " | ".join(cells) + " |")
md64 = f"""## Run 64 — Richer neighbour features, label-noise filtering and leakage checks

**Table 1 — extra neighbour features on top of the Run 54 encoding** (v3 table, standard 5-fold CV, 10 seeds, fixed models; cells macro-F1 (change vs the encoding alone, paired one-sided p over seeds)). Encoding alone: ExtraTrees / RandomForest / CatBoost = {base}.

| extra feature block | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{chr(10).join(er)}

Only the twin-label block gives a nominal ExtraTrees gain (+0.004, p = 0.04), but it hurts RandomForest and CatBoost, so it is not adopted; every other block, and all of them together, are neutral or negative. The seven features of Run 54 already capture what the neighbourhood can tell.

**Table 2 — in-fold label-noise filtering** (confident-learning style: inner 5-fold out-of-fold probabilities inside each training fold; test rows never touched; with the Run 54 encoding; macro-F1 (change, p)). No filtering: ExtraTrees {np.array(N['ET|none'])[:,0].mean():.4f}, RandomForest {np.array(N['RF|none'])[:,0].mean():.4f}.

| treatment of training rows | ExtraTrees | RandomForest |
|---|---|---|
{chr(10).join(nr)}

Removing or down-weighting rows that the model finds "unlikely" never helps: the rows that look wrong to the model carry real, learnable signal (they are mostly the hard minority-class variants), and only seven curated labels were demonstrably wrong in Run 58. The labels are nevertheless not perfectly clean: the 43 cross-species pairs of the same variant (same subunit, position and substitution) agree on the class in 34 cases (79%; human–mouse 29 of 33), so some of the remaining error is label disagreement that no model can remove.

**Leakage checks on the encoding** (ExtraTrees, v3 table). With the labels shuffled *within each subunit* (this keeps gene-level class priors but destroys any position-specific signal) 12 times: no encoding 0.382, correct encoding 0.378 (paired change −0.005, p = 0.73), i.e. the encoding does not create signal out of nothing; a deliberately broken variant that lets training rows see their own label scores 0.356, below both, confirming that this particular mistake would show up as a drop rather than hide. A global label shuffle gives macro-F1 0.344 (chance level 0.33). The cached feature matrix was also rebuilt from scratch with every cache disabled and found identical to the one used in all runs (maximum absolute difference 0), one preprocessing step is fitted on all rows: the 16 ESM-2 principal components are a label-free PCA over every variant in the table (including the ones that are later in a test fold); removing these 16 columns changes macro-F1 by −0.003 (ExtraTrees), −0.002 (RandomForest) and +0.004 (CatBoost), none significant, so this transductive step cannot be what drives any result; and the v3 table passes independent checks (0 human rows with a wild-type residue different from the reference at the recorded position, 0 duplicate keys within a species, 0 positions outside the sequence).
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md63)); nb.cells.append(nbformat.v4.new_markdown_cell(md64)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
