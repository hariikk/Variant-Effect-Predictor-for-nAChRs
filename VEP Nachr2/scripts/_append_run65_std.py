# -*- coding: utf-8 -*-
import json, numpy as np, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
S = json.load(open("results/enc_scales.json")); O = json.load(open("results/enc_oof.json")); BL = json.load(open("results/blends.json")); BC = json.load(open("results/radius_blend_confirm.json"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 65 ")]
def cell(D, mn, nm, ref):
    a, b = np.array(D[f"{mn}|{nm}"]), np.array(D[f"{mn}|{ref}"]); return f"{a[:,0].mean():.4f} ({a[:,0].mean()-b[:,0].mean():+.4f}, p={paired_greater(a[:,0], b[:,0])[1]:.2f})"
sc = "\n".join(f"| {lab} | " + " | ".join(cell(S, mn, nm, "enc") for mn in ("ET", "RF", "CB")) + " |" for nm, lab in (("enc+gene prior", "+ class fractions of all training rows of the same subunit (leave-one-out for training rows)"), ("enc+r20", "+ same-subunit class fractions within ±20 residues"), ("enc+r50", "+ same-subunit class fractions within ±50 residues"), ("enc+substituted-aa prior", "+ class fractions of same-subunit rows with the same substituted amino acid"), ("enc+gene prior+r20", "gene prior and ±20 window together")))
oo = "\n".join(f"| {lab} | " + " | ".join(cell(O, mn, nm, "loo") for mn in ("ET", "RF", "CB")) + " |" for nm, lab in (("kfold5", "5-fold out-of-fold encoding"), ("kfold10", "10-fold out-of-fold encoding"), ("kfold20", "20-fold out-of-fold encoding")))
bl = "\n".join(f"| {lab} | {cell(BL, 'ET', nm, 'enc r5')} | {cell(BL, 'RF', nm, 'enc r5')} | {cell(BL, 'CB', nm, 'enc r5')} |" for nm, lab in (("blend r3+r5+r8", "seeds 0–9, v3 table: mean of three models with the encoding at radius 3, 5, 8"), ("blend base+r5", "seeds 0–9, v3 table: mean of the model without and with the encoding")))
bc = "\n".join(f"| {ds}, seeds 10–19: radii {k} | " + " | ".join(cell(BC, mn, k, "r5 only") if False else cell({f'{mn}|{kk}': BC[f'{ds}|{mn}|{kk}'] for kk in ('r5 only', k)}, mn, k, 'r5 only') for mn in ("ET", "RF", "CB")) + " |" for ds in ("v3 943", "orig 763") for k in ("r3,5,8", "r2,4,6,8,10", "r3,5,8,12,20"))
b1 = " / ".join(f"{np.array(S[f'{m}|enc'])[:,0].mean():.4f}" for m in ("ET", "RF", "CB"))
md = f"""## Run 65 — Coarser scales, gene prior, and how the training rows are encoded

Same protocol as Run 64 (v3 table, standard 5-fold CV, 10 seeds, fixed models; cells macro-F1 (change, paired one-sided p over seeds)). Reference: the Run 54 encoding alone, ExtraTrees / RandomForest / CatBoost = {b1}.

**Table 1 — more neighbourhood information on top of the encoding**

| added block | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{sc}

Wider windows and a substituted-amino-acid prior are neutral. An explicit gene-level prior, encoded leave-one-out like the neighbours, *hurts* RandomForest (−0.017) and collapses CatBoost (0.527, −0.139): for a feature that is the same for every row of a subunit, the leave-one-out value changes by a tiny amount that depends on the row's own label, so a flexible model can read the training label back out of it and learns something that does not exist for test rows. This is the well-known failure of leave-one-out target encoding, and it is the reason the encoding is checked below. The positional windows do not suffer from it, because the neighbour set differs from row to row.

**Table 2 — is leave-one-out encoding of the training rows hurting the positional encoding?** The alternative is K-fold (out-of-fold) encoding: the training rows are split into K inner folds and each is encoded from the other K − 1 folds only, so no row's encoding contains its own label by construction and the train-side values are distributed like the test-side ones.

| training-row encoding (vs leave-one-out) | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{oo}

K-fold encoding is indistinguishable from leave-one-out (all changes within ±0.004, none significant at p < 0.05), so the gain of Run 54 does not come from an artefact of the leave-one-out construction; it is kept because it is simpler and uses all training neighbours. Together with the shuffled-label check in Run 64 this settles the leakage question for the encoding.

**Table 3 — blending models that use different window radii** (mean of the class probabilities; change vs the single radius-5 encoding)

| blend | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{bl}
{bc}

On the first ten seeds the three-radius blend looked like a small, consistent gain (+0.003 to +0.006, p between 0.01 and 0.05 for all three models). That is the kind of result that should be re-tested on seeds it was not selected on: on fresh seeds 10–19 the gain shrinks to +0.001 on the v3 table and is slightly negative on the original 763 rows for every radius set and every model, so it is noise and is not adopted. Blending the model without the encoding with the one with it is neutral to negative.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
