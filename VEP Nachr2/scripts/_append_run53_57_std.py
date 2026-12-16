# -*- coding: utf-8 -*-
"""Append Runs 53-57 (standard-CV only) to results.ipynb. Idempotent."""
import json, numpy as np, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
R = lambda f: json.load(open(f"results/{f}"))
def ms(a): a = np.array(a); return a[:, 0].mean(), a[:, 1].mean()
def dp(a, b):
    a, b = np.array(a)[:, 0], np.array(b)[:, 0]; return a.mean() - b.mean(), paired_greater(a, b)[1]
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells = [c for c in nb.cells if not any(''.join(c.source).startswith(f"## Run {k} ") for k in (53, 54, 55, 56, 57))]
cells = []
# ---------------- Run 53
v = R("variantkey_cv.json"); rows = []
for k, d in v.items():
    ds, mn = k.split("|"); r, g = np.array(d["random"]), np.array(d["keygrouped"])
    rows.append(f"| {ds} | {mn} | {r[:,0].mean():.4f} / {r[:,1].mean():.4f} | {g[:,0].mean():.4f} / {g[:,1].mean():.4f} | {d['delta']:+.4f} |")
cells.append(f"""## Run 53 — Do duplicate variants inflate the scores? (variant-key grouped vs random folds)

After de-duplication, 41 variant keys (gene, position, wild type, mutant) still occur in more than one species (83 rows: 34 human/mouse, 5 human/rat, 1 human/mouse/rat, 1 mouse/rat; 33 of the 41 carry the same label in both species, 8 conflict). Under random folds one copy can sit in the training set while its twin is tested. I compared ordinary stratified 5-fold CV with `StratifiedGroupKFold` where every copy of a variant key stays on the same side (10 seeds, fixed models, all 82 features). Cells are macro-F1 / micro-F1.

| table | model | random folds | variant-key-grouped folds | grouped − random (macro) |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

The sign is not consistent (ExtraTrees 0.000/0.000, RandomForest +0.010/−0.007, CatBoost −0.001/−0.011), so duplicate cross-species twins are not a systematic source of optimism: only CatBoost on the 910-row table drops noticeably (−0.011, paired p = 0.010). The 8 variants whose labels differ between species are kept as they are (they are real experimental disagreements between orthologues, not curation errors).
""")
# ---------------- Run 54
sw, cf, kn, d3 = R("target_enc_sweep.json"), R("target_enc_confirm.json"), R("enc_kernels.json"), R("enc_3d.json")
def rowsw(ds):
    out = []
    for arm in ("r0", "r1", "r2", "r3", "r5", "r8", "r3 a=1", "r3 a=10"):
        cells_ = []
        for mn in ("ET", "RF", "CB"):
            b, a = sw[f"{ds}|{mn}|base"], sw[f"{ds}|{mn}|{arm}"]; d, p = dp(a, b); cells_.append(f"{ms(a)[0]:.4f} ({d:+.4f}, p={p:.3f})")
        out.append(f"| {arm.replace('r', '±', 1) if arm[0]=='r' and arm[1].isdigit() else arm} | " + " | ".join(cells_) + " |")
    base = " | ".join(f"{ms(sw[f'{ds}|{mn}|base'])[0]:.4f}" for mn in ("ET", "RF", "CB"))
    return f"| *no encoding (82 features)* | {base} |\n" + "\n".join(out)
def rowcf(ds, arms):
    out = []
    for arm in arms:
        cells_ = []
        for mn in ("ET", "RF", "CB"):
            b, a = cf[f"{ds}|{mn}|base"], cf[f"{ds}|{mn}|{arm}"]; d, p = dp(a, b); cells_.append(f"{ms(a)[0]:.4f} ({d:+.4f}, p={p:.3f})")
        out.append(f"| {arm} | " + " | ".join(cells_) + " |")
    base = " | ".join(f"{ms(cf[f'{ds}|{mn}|base'])[0]:.4f}" for mn in ("ET", "RF", "CB"))
    return f"| *no encoding (82 features)* | {base} |\n" + "\n".join(out)
krows = []
for arm in ("hard5", "gauss2", "gauss4", "gauss2_4", "nearest", "hard5+nearest", "hard5+samemut5", "gauss2_4+nearest"):
    krows.append(f"| {arm} | " + " | ".join(f"{ms(kn[f'{mn}|{arm}'])[0]:.4f} ({dp(kn[f'{mn}|{arm}'], kn[f'{mn}|base'])[0]:+.4f}, p={dp(kn[f'{mn}|{arm}'], kn[f'{mn}|base'])[1]:.3f})" for mn in ("ET", "RF", "CB")) + " |")
kb = " | ".join(f"{ms(kn[f'{mn}|base'])[0]:.4f}" for mn in ("ET", "RF", "CB"))
drows = []
for arm in ("seq hard5+nearest", "3D r8,r12+nearest", "3D r8 only", "seq + 3D", "seq + 3D r8"):
    drows.append(f"| {arm} | " + " | ".join(f"{ms(d3[f'{mn}|{arm}'])[0]:.4f} ({dp(d3[f'{mn}|{arm}'], d3[f'{mn}|base'])[0]:+.4f}, p={dp(d3[f'{mn}|{arm}'], d3[f'{mn}|base'])[1]:.3f})" for mn in ("ET", "RF", "CB")) + " |")
lg0, lg1 = cf["logo|ET|base"], cf["logo|ET|enc r5"]
tw = json.load(open("results/enc_twins.json")); twr = " , ".join(f"{nm} {np.mean(tw[mn+'|enc'],0)[0]:.4f} with twins vs {np.mean(tw[mn+'|enc, twins removed'],0)[0]:.4f} without (base {np.mean(tw[mn+'|base'],0)[0]:.4f})" for mn, nm in (("ET","ExtraTrees"),("RF","RandomForest"),("CB","CatBoost")))
cells.append(f"""## Run 54 — In-fold positional target encoding (the first feature family that lifts every model)

**Idea.** For each variant, summarise the labels of the *training* variants that sit near it in the same subunit: smoothed class fractions (LOF / NNE / GOF, Laplace-style prior α = 3) and log(1 + count) of training variants within ±r residues, plus the distance (in residues) to the nearest training variant of each class. Training rows are encoded leave-one-out (their own label is never used), test rows only ever see training rows, and it is recomputed inside every CV fold. Everything below is standard stratified 5-fold CV on fixed models; cells are macro-F1 (change vs the same model without the encoding, paired one-sided p over seeds).

**Table 1 — window radius, 910-row table, seeds 0–9** (smoothing α = 3 unless stated)

| window | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{rowsw('plus910')}

**Table 2 — the same on the original 763 rows, seeds 0–9**

| window | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{rowsw('orig763')}

**Table 3 — other kernels and extra pieces, 910 rows, seeds 0–9**

| encoding | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
| *no encoding (82 features)* | {kb} |
{chr(10).join(krows)}

(`gaussσ` = Gaussian-weighted class mass with σ residues; `nearest` = distance to the nearest labelled variant of each class; `samemut5` = neighbours with the same mutant residue.) The best simple recipe is **±5 window + nearest-labelled-variant distance**.

**Table 4 — 3-D neighbours instead of sequence neighbours** (each gene's own cryo-EM/AlphaFold chain, Cα–Cα ≤ 8 / 12 Å; 852 of 910 rows have coordinates), 910 rows, seeds 0–9

| encoding | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{chr(10).join(drows)}

3-D neighbours help (+0.006 to +0.020) but are never better than sequence neighbours and do not add to them, so the final recipe uses sequence neighbours only.

**Table 5 — replication on fresh seeds 10–19.**

| 910 rows, seeds 10–19 | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{rowcf('plus910', ('enc r5', 'enc r3 a10'))}

| 763 rows, seeds 10–19 | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{rowcf('orig763', ('enc r5', 'enc r3 a10'))}

**What this means.**
- The gain is real under standard CV and replicates on fresh seeds for all three tree models: roughly +0.01 (ExtraTrees, RandomForest) to +0.02–0.03 (CatBoost).
- The encoding works by letting a variant borrow the labels of labelled variants close to it in the same subunit (many of which come from the same scanning study), which is legitimate when such neighbours exist (a new variant in a well-studied region) but it is *not* evidence that the model generalises to a gene without labelled neighbours.
- It cannot help an unseen subunit: leave-one-gene-out ExtraTrees, 910 rows: {lg0[0]:.4f} / {lg0[1]:.4f} (macro / micro) without the encoding vs {lg1[0]:.4f} / {lg1[1]:.4f} with it (no neighbours exist, so it is a no-op). It also does not hurt there.
- It does not live off cross-species twins: removing every neighbour that has the same variant key (gene, position, wild type, mutant) from the encoding, on the 943-row v3 table (10 seeds, macro-F1): {twr}.
""")
# ---------------- Run 55
gn = R("gnomad_aug.json"); grows = []
for arm in ("AF>=1e-4 w1.0", "AF>=1e-4 w0.3", "AF>=1e-5 w0.1", "AF>=1e-5 w0.03"):
    grows.append(f"| {arm} | " + " | ".join(f"{ms(gn[f'{mn}|{arm}'])[0]:.4f} ({dp(gn[f'{mn}|{arm}'], gn[f'{mn}|base'])[0]:+.4f}, p={dp(gn[f'{mn}|{arm}'], gn[f'{mn}|base'])[1]:.3f})" for mn in ("ET", "RF", "CB")) + " |")
gb = " | ".join(f"{ms(gn[f'{mn}|base'])[0]:.4f}" for mn in ("ET", "RF", "CB"))
cells.append(f"""## Run 55 — gnomAD common missense variants as weak "no net effect" training rows (negative)

Idea: population-common missense variants in the 16 genes (gnomAD r4; wild-type residue checked against the reference, variants already in the dataset removed) are probably functionally tolerated, so they could enlarge the thin NNE class. 206 variants have allele frequency ≥ 1e-4 and 1,433 have ≥ 1e-5. They were added to the *training folds only* with label NNE and a down-weight (never evaluated). Standard 5-fold CV, 910 rows, 10 seeds, fixed models; cells are macro-F1 (change, paired p that the augmentation helps).

| training-only gnomAD rows | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
| *none* | {gb} |
{chr(10).join(grows)}

Result: it hurts almost everywhere (up to −0.03 macro-F1). The model learns that "unstudied, mostly C-terminal / loop positions → NNE" and starts calling studied variants NNE (NNE F1 drops while precision falls). Only RandomForest at the weakest weight (1,433 rows × 0.03) shows a nominal +0.005 (p = 0.042), which I do not trust given 11 other cells go the other way. Population frequency is not a usable weak label for functional neutrality in this dataset.
""")
# ---------------- Run 56
me = R("models_with_enc.json"); names = []
for k in me:
    n = k.split("|")[0]
    if n not in names: names.append(n)
mrows = []
for n in names:
    cs = []
    for ds in ("orig", "plus"):
        b, e = np.array(me[f"{n}|{ds}|base"]), np.array(me[f"{n}|{ds}|enc"]); d, p = dp(e, b)
        cs.append(f"{b[:,0].mean():.4f} / {b[:,1].mean():.4f} | {e[:,0].mean():.4f} / {e[:,1].mean():.4f} | {d:+.4f} (p={p:.3f})")
    mrows.append(f"| {n} | " + " | ".join(cs) + " |")
cells.append(f"""## Run 56 — All 12 models with and without the positional encoding (fixed parameters, standard CV, 10 seeds)

Same fixed hyper-parameters as Run 51's fixed-model table; the encoding is the Run 54 recipe (±5 window class fractions + count + nearest-labelled-variant distance per class, computed inside every fold). Each cell pair is macro-F1 / micro-F1; the last cell of each block is the change in macro-F1 with the paired one-sided p.

| model | 763 rows: without | 763 rows: with | change | 910 rows: without | 910 rows: with | change |
|---|---|---|---|---|---|---|
{chr(10).join(mrows)}

Every model class improves and the simple / linear models improve most (logistic regression +0.06 to +0.07, SVMs +0.04 to +0.06, AdaBoost +0.02 to +0.06), because the encoding hands them the local label density that tree ensembles can already approximate from the raw position. Ranking after the encoding is still led by ExtraTrees. The strongest linear models (logistic regression, linear SVM) now reach 0.62–0.63 macro-F1 versus 0.54–0.58 before. The same caveat as Run 54 applies: a large part of the lift is same-study neighbour information.
""")
# ---------------- Run 57
he = R("headline_enc.json"); hrows = []
for k, v_ in he.items():
    ds, mn, tag = k.split("|"); m, lo, hi = v_["mean"], v_["lo"], v_["hi"]
    hrows.append(f"| {ds} | {dict(ET='ExtraTrees',RF='RandomForest',CB='CatBoost')[mn]} | {'with encoding' if tag=='enc' else 'without'} | {m[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {m[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} | {m[5]:.3f} | {m[6]:.3f} |")
b0 = list(he.values())[0]["baseline"]
cells.append(f"""## Run 57 — Headline with the positional encoding (fixed models, standard 5-fold CV, 20 seeds)

Fixed ExtraTrees / RandomForest / CatBoost (500 / 500 / 300 iterations, class-balanced), 82 features, with or without the Run 54 encoding. Means over 20 seeds; the 95% intervals are a row bootstrap (2,000 resamples) of the seed-averaged out-of-fold class probabilities.

| table | model | features | macro-F1 [95% CI] | micro-F1 = accuracy [95% CI] | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(hrows)}
| original 763 | always predict LOF | – | {b0[0]:.3f} | {b0[1]:.3f} | {b0[2]:.3f} | {b0[3]:.3f} | {b0[4]:.3f} | 0.000 | 0.000 |

Reading guide: the intervals overlap because they reflect the uncertainty of having only a few hundred variants; the paired seed-level tests in Runs 54 and 56 are what establish the improvement. Quote the encoded numbers only together with the Run 54 caveat (same-study neighbours; no benefit for an unseen subunit; leave-one-gene-out stays at ≈ 0.51).
""")
for c in cells: nb.cells.append(nbformat.v4.new_markdown_cell(c))
nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
