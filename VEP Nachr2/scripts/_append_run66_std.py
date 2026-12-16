# -*- coding: utf-8 -*-
import json, numpy as np, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
R = lambda f: json.load(open(f"results/{f}.json"))
A0, A1, X2, SE, HL, CK, CX, H2, AO, G1, G2, FO, HI, KN, EM0, EM1, O7, LG = R("spatial_enc"), R("spatial_enc_s10"), R("spatial2_s0"), R("spatial_sens_s0"), R("headline_spatial"), R("spatial_checks"), R("complex_enc_s0"), R("hop2_s0"), R("a7_open_s0"), R("et_grid_both_blocks"), R("et_grid2_leaf2"), R("final_oof_leaf2"), R("hier_s0"), R("knn_blocks_s0"), R("emb_knn_s0"), R("emb_knn_s10"), R("orig763_final"), R("logo_final")
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 66 ")]
def cell(D, key, ref):
    a, b = np.array(D[key]), np.array(D[ref]); return f"{a[:,0].mean():.4f} ({a[:,0].mean()-b[:,0].mean():+.4f}, p={paired_greater(a[:,0], b[:,0])[1]:.3f})"
M = ("ET", "RF", "CB")
d1 = "\n".join(f"| {lab} | " + " | ".join(cell(A0, f"{m}|{nm}", f"{m}|seq") for m in M) + " |" for nm, lab in (("s3_8", "+ 3-D block, all neighbours within 8 Å (including sequence-near ones)"), ("s3_12", "+ 3-D block, all neighbours within 12 Å (including sequence-near ones)"), ("only_10", "3-D block (non-local, 10 Å) *instead of* the sequence block"), ("nl_10", "**+ non-local 3-D block, 10 Å** (sequence separation > 5)"), ("nl_14", "+ non-local 3-D block, 14 Å")))
d2 = "\n".join(f"| {lab} | " + " | ".join(cell(A1, f"{m}|{nm}", f"{m}|seq") for m in M) + " |" for nm, lab in (("nl_8", "8 Å"), ("nl_10", "**10 Å**"), ("nl_12", "12 Å"), ("nl_14", "14 Å")))
h = lambda k: np.array(HL[k])
hl = "\n".join(f"| {mn} | {lab} | {h(f'{m}|{a}')[:,0].mean():.4f} | {h(f'{m}|{a}')[:,1].mean():.4f} | {h(f'{m}|{a}')[:,2].mean():.3f} / {h(f'{m}|{a}')[:,3].mean():.3f} / {h(f'{m}|{a}')[:,4].mean():.3f} |" for m, mn in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")) for a, lab in (("base", "82 base features"), ("seq", "+ sequence-window block (Run 54)"), ("seq+sp", "+ sequence-window + non-local 3-D block")))
dl = "\n".join(f"| {mn} | {cell(HL, f'{m}|seq', f'{m}|base')} | {cell(HL, f'{m}|seq+sp', f'{m}|seq')} | {cell(HL, f'{m}|seq+sp', f'{m}|base')} |" for m, mn in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")))
ex = "\n".join(f"| {lab} | " + " | ".join(cell(X2, f"{m}|{nm}", f"{m}|nl10") for m in M) + " |" for nm, lab in (("nl10+xm10", "+ cross-subunit neighbours of all 16 genes in the CHRNA7 frame (10 Å)"), ("nl10+xp10", "+ the same inside the 7EKT homopentamer (interfaces between chains)"), ("nl10+nl6", "+ a second, tighter radius (6 Å)"), ("nl8+nl12", "two radii (8 and 12 Å) instead of one")))
cxr = "\n".join(f"| {lab} | " + " | ".join(cell(CX, f"{m}|{nm}", f"{m}|nl10") for m in M) + " |" for nm, lab in (("cxa10", "assembled complex (9DMG, 6CNJ, 6PV7, 7EKT pentamers) instead of one chain: neighbours in the same or other subunits within 10 Å"), ("nl10+cxb10", "+ only neighbours in *other* subunits of the assembled complex (interfaces), 10 Å")))
h2r = f"| + two-step neighbours (labelled variants reachable via a sequence-near or 3-D neighbour, not adjacent themselves) | " + " | ".join(cell(H2, f"{m}|hop2", f"{m}|ref") for m in M) + " |"
aor = "\n".join(f"| {lab} | " + " | ".join(cell(AO, f"{m}|{nm}", f"{m}|nl10") for m in M) + " |" for nm, lab in (("open", "CHRNA7 rows use the open-state structure (7KOX) instead of the closed 7EKT"), ("min", "CHRNA7 rows use the shorter of the closed and open distances"), ("both", "closed block plus an extra open-state block")))
se = "\n".join(f"| {lab} | " + " | ".join(cell(SE, f"{m}|{nm}", f"{m}|ref") for m in M) + " |" for nm, lab in (("ss0", "no sequence-separation exclusion (all 3-D neighbours)"), ("ss2", "exclude only neighbours with position difference ≤ 2"), ("ss10", "exclude neighbours with position difference ≤ 10"), ("k6", "Gaussian kernel σ = 6 Å instead of a hard radius"), ("k8", "Gaussian kernel σ = 8 Å")))
sh = {k: np.array(v) for k, v in CK["shuffle"].items()}
def g(D, k): a = np.array(D[k]); return a[:, 0].mean(), a[:, 1].mean()
def gcell(D, k, ref):
    a, b = np.array(D[k]), np.array(D[ref]); return f"{a[:,0].mean():.4f} / {a[:,1].mean():.4f} ({a[:,0].mean()-b[:,0].mean():+.4f}, p={paired_greater(a[:,0], b[:,0])[1]:.3f})"
REF3 = "ref (sqrt, leaf3)"
LBL = {"leaf1": "min_samples_leaf 1", "leaf2": "**min_samples_leaf 2**", "leaf5": "min_samples_leaf 5", "mf0.2": "max_features 0.2", "mf0.35": "max_features 0.35", "mf0.5": "max_features 0.5", "mf0.2 leaf2": "max_features 0.2, leaf 2", "log2": "max_features log2", "n1500": "1500 trees", "depth12": "max depth 12", "ccp": "cost-complexity pruning 0.002", "mf0.15 leaf4": "max_features 0.15, leaf 4", "no class weight": "no class weighting", "mf0.15": "max_features 0.15", "mf0.25": "max_features 0.25", "split5": "min_samples_split 5", "split4 leaf1": "min_samples_split 4, leaf 1", "n1000": "1000 trees", "leaf2 depth20": "max depth 20", "entropy": "entropy criterion"}
g1 = chr(10).join(f"| {LBL.get(nm, nm)} | {gcell(G1, nm + '|0-9', REF3 + '|0-9')} | " + (gcell(G1, nm + '|10-19', REF3 + '|10-19') if nm + '|10-19' in G1 else "not run") + " |" for nm in ("leaf1", "leaf2", "leaf5", "mf0.2", "mf0.35", "mf0.5", "mf0.2 leaf2", "log2", "n1500", "depth12", "ccp", "mf0.15 leaf4"))
g2 = chr(10).join(f"| leaf 2 + {LBL.get(nm, nm)} | {gcell(G2, nm + '|0-9', 'ref (leaf2)|0-9')} | " + (gcell(G2, nm + '|10-19', 'ref (leaf2)|10-19') if nm + '|10-19' in G2 else "not run") + " |" for nm in ("entropy", "no class weight", "mf0.15", "mf0.25", "split5", "split4 leaf1", "n1000", "leaf2 depth20"))
F, B = FO["final"], FO["base"]; cm = np.array(F["cm"]); cl = ("LOF", "NNE", "GOF")
fo = chr(10).join(f"| {lab} | {np.mean(np.array(D['per_seed'])[:,0]):.4f} | {np.mean(np.array(D['per_seed'])[:,1]):.4f} | {D['pooled'][0]:.4f} | {D['pooled'][1]:.4f} |" for lab, D in (("82 base features", B), ("both neighbour blocks", F)))
cmt = chr(10).join(f"| true {cl[i]} | " + " | ".join(str(cm[i, j]) for j in range(3)) + f" | {F['rec'][i]:.2f} |" for i in range(3)); prt = " | ".join(f"{F['prec'][j]:.2f}" for j in range(3))
spt = chr(10).join(f"| {sp} | {B['species'][sp][0]:.3f} / {B['species'][sp][1]:.3f} | {F['species'][sp][0]:.3f} / {F['species'][sp][1]:.3f} |" for sp in ("human", "mouse", "rat"))
gt = chr(10).join(f"| {gn} | {F['gene'][gn][0]} | {B['gene'][gn][1]:.2f} -> {F['gene'][gn][1]:.2f} |" for gn in F["gene"] if F["gene"][gn][0] >= 25)

hr = chr(10).join(f"| {lab} | {np.array(HI[k])[:,0].mean():.4f} / {np.array(HI[k])[:,1].mean():.4f}" + ("" if k == "multi" else f" ({np.array(HI[k])[:,0].mean()-np.array(HI['multi'])[:,0].mean():+.4f}, p={paired_greater(np.array(HI[k])[:,0], np.array(HI['multi'])[:,0])[1]:.3f})") + " |" for k, lab in (("multi", "ordinary 3-class model (reference)"), ("ovr", "three one-vs-rest models, probabilities normalised"), ("h_lof", "two stages: LOF vs rest, then NNE vs GOF"), ("h_nne", "two stages: NNE vs rest, then LOF vs GOF"), ("h_gof", "two stages: GOF vs rest, then LOF vs NNE")))
kr = chr(10).join(f"| {lab} | " + " | ".join(cell(KN, f"{m}|{nm}", f"{m}|ref") for m in M) + " |" for nm, lab in (("knn3d5", "5 nearest 3-D neighbours (non-local) instead of the 10 Å radius block"), ("knn3d3", "3 nearest 3-D neighbours instead of the radius block"), ("nl10+knn3d5", "radius block + 5-nearest block"), ("nl10+knn3d10", "radius block + 10-nearest block"), ("nl10+knnseq5", "radius block + 5 nearest along the sequence")))

er = chr(10).join([f"| {lab} (seeds 0–9) | " + " | ".join(cell(EM0, f"{m}|{nm}", f"{m}|ref") for m in M) + " |" for nm, lab in (("all_5", "5 nearest in ESM-2 space, all subunits"), ("all_15", "15 nearest, all subunits"), ("same_5", "5 nearest, same subunit"), ("same_10", "10 nearest, same subunit"))] + [f"| {lab} (seeds 10–19) | " + " | ".join(cell(EM1, f"{m}|{nm}", f"{m}|ref") for m in M) + " |" for nm, lab in (("same_10", "10 nearest, same subunit"), ("same_20", "20 nearest, same subunit"))])

o7 = chr(10).join(f"| {lab} | " + " | ".join(f"{np.array(O7[f'leaf{lf}|{a}'])[:,0].mean():.4f} / {np.array(O7[f'leaf{lf}|{a}'])[:,1].mean():.4f}" for lf in (3, 2)) + " |" for a, lab in (("base", "82 base features"), ("seq", "+ sequence-window block"), ("seq+sp", "+ sequence-window + non-local 3-D block")))
o7p = paired_greater(np.array(O7["leaf2|seq+sp"])[:,0], np.array(O7["leaf2|seq"])[:,0])[1]

md = f"""## Run 66 — Neighbours in 3-D space, not only along the sequence (non-local structural encoding)

**Idea.** The Run 54 encoding asks "what are the labelled variants within ±5 residues *along the chain* doing?". Two residues far apart in the sequence can still touch in the folded subunit (the loop-C / M2–M3 / β-sandwich contacts), and functional effects cluster in space, not only along the sequence. For every variant we therefore also look at labelled **training** variants of the same subunit that are within a distance cut-off in the subunit's own 3-D structure (Cβ–Cβ, Cα for glycine; PDB chain from `PDB_MAPPING`, AlphaFold model where no experimental structure exists) **but more than 5 residues away in sequence** (the sequence-near ones are already in the Run 54 block). Seven extra columns, same layout as Run 54: smoothed class fractions, log-count, distance to the nearest training variant of each class. As in Run 54 the block is rebuilt inside every training fold (training rows leave-one-out; test rows see only training labels), and the structures contain no labels. Residues not resolved in the structure (59 of 943 rows, mostly the disordered CHRNA4 intracellular loop) simply get no 3-D neighbours.

Protocol: v3 table (943 rows), fixed models (ExtraTrees 500 trees / RandomForest / CatBoost), standard stratified 5-fold CV. Cells are macro-F1 (change vs the reference named in the heading, paired one-sided p over seeds). The always-LOF baseline is 0.223 macro / 0.502 micro.

**Table 1 — what kind of 3-D neighbours help (seeds 0–9; reference = Run 54 sequence block alone)**

| block added | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{d1}

Only the *non-local* neighbours help. Adding 3-D neighbours that include the sequence-near ones (which the Run 54 block already covers) does nothing, and the 3-D block cannot replace the sequence block.

**Table 2 — fresh seeds 10–19, radius scan (the non-local block was chosen on seeds 0–9, so this is the confirmation)**

| radius | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{d2}

The gain reproduces on seeds the choice never saw (ExtraTrees +0.009, p = 0.002; RandomForest +0.008; CatBoost +0.005) and is positive for all three model families at 10–14 Å. 10 Å is the radius used below; it was the best on both seed sets for ExtraTrees, but the differences between 10, 12 and 14 Å are inside the noise.

**Table 3 — headline, 20 seeds (0–19), all three models, with and without each block**

| model | features | macro-F1 | micro-F1 | F1 LOF / NNE / GOF |
|---|---|---:|---:|---|
{hl}

| model | sequence block vs base | 3-D block on top of the sequence block | both blocks vs base |
|---|---|---|---|
{dl}

**ExtraTrees with both blocks reaches 0.690 macro-F1 / 0.713 micro-F1** (the 82-feature base is 0.667 / 0.691) with the settings of Runs 54–65; Table 5 below lowers `min_samples_leaf` and reaches 0.696 / 0.721, the best result so far on the v3 table. The 3-D block adds +0.009 over the Run 54 block for ExtraTrees (p < 0.001), +0.006 for RandomForest and +0.005 for CatBoost, and the gain is spread over all three classes (NNE 0.640 → 0.652, GOF 0.621 → 0.632, LOF 0.782 → 0.786).

**Table 4 — extensions and design variants that did not beat the single 10 Å non-local block** (seeds 0–9, change vs that block)

| variant | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{ex}
{cxr}
{h2r}
{aor}
{se}

None of these is adopted. Using the real assembled receptors (each chain assigned to its gene by sequence identity, neighbours counted across subunit interfaces) is also neutral or slightly negative, so the benefit is specific to the within-subunit fold. Extra scales and pentamer interfaces are neutral; cross-subunit neighbours (mapped to CHRNA7 numbering through the paralogue alignment) give ExtraTrees a small +0.003 (p = 0.013, seeds 0–9 only, not re-tested) but hurt RandomForest and CatBoost, which is the pattern of a chance gain, so they are left out. The sequence-separation exclusion matters (without it ExtraTrees loses 0.007). A Gaussian kernel instead of a hard cut-off helps RandomForest (+0.005) but not ExtraTrees or CatBoost, so the simple radius is kept.

**Table 5 — ExtraTrees settings on top of both blocks** (macro / micro; change in macro vs the reference of that grid, paired one-sided p over seeds). The first grid (reference: 500 trees, √features, `min_samples_leaf` = 3) was run on seeds 0–9; the three best were repeated on the fresh seeds 10–19.

| setting | seeds 0–9 | seeds 10–19 |
|---|---|---|
{g1}

Smaller leaves help once the neighbour blocks are in: `min_samples_leaf` = 2 gains +0.006 on seeds 0–9 and +0.0065 on the untouched seeds 10–19 (p = 0.012). A second grid around the new setting finds nothing that survives the fresh seeds (reference = leaf 2):

| setting | seeds 0–9 | seeds 10–19 |
|---|---|---|
{g2}

`max_features` = 0.15 looked like +0.004 on seeds 0–9 and was −0.001 on seeds 10–19, i.e. noise, so the final settings are 500 trees, √features, `min_samples_leaf` = 2, class-balanced.

**Table 6 — final model: ExtraTrees, both neighbour blocks, `min_samples_leaf` = 2, 20 seeds.** *Per-seed* is the mean of the 20 single-model scores (the honest number for one model). *Pooled* averages the 20 seeds' out-of-fold probabilities before taking the class (a 20-model ensemble, so it is higher).

| features | per-seed macro-F1 | per-seed micro-F1 | pooled macro-F1 | pooled micro-F1 |
|---|---:|---:|---:|---:|
{fo}

(`min_samples_leaf` = 2 also helps the 82-feature model, 0.667 → 0.676 per seed, so about half of the small-leaf gain is generic; the two neighbour blocks add +0.020 on top of it.)

Pooled confusion matrix of the final model (rows = true class; columns = predicted class; last column = recall; precision per predicted class {prt}):

| | pred LOF | pred NNE | pred GOF | recall |
|---|---:|---:|---:|---:|
{cmt}

| species | macro / micro, 82 base features (pooled) | macro / micro, final model (pooled) |
|---|---|---|
{spt}

Most subunits gain or stay level (CHRNB2 +0.11, CHRNA4 +0.08, CHRND +0.05); CHRNB4 (51 rows) drops from 0.47 to 0.30 micro-F1 and CHRNA9 (25 rows) is level at a low 0.4, so the average gain is not uniform.

| subunit (≥ 25 rows) | rows | micro-F1 (pooled), base -> final |
|---|---:|---|
{gt}

**Table 7 — two more things that did not help** (seeds 0–9). *Decomposing the problem* (ExtraTrees, leaf 2, both blocks; macro / micro, change in macro, p vs the ordinary model):

| formulation | macro / micro |
|---|---|
{hr}

*k-nearest-neighbour versions of the blocks* (always give an answer, no empty neighbourhoods; cells macro-F1 with change vs the radius block alone, ExtraTrees with leaf 2, the other two with their Run 56 settings):

| variant | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{kr}

Neither helps: a single multi-class ExtraTrees is as good as any decomposition, and fixed-k neighbour lists are no better than the distance cut-off. A per-class rescaling of the predicted probabilities, tuned for macro-F1 on held-out rows (the earlier model with the sequence block only, 10 seeds), also changed nothing (ExtraTrees −0.002, RandomForest −0.004, CatBoost −0.004; the balanced class weights are already about right).

*Label neighbours in ESM-2 space* (the 16 label-free ESM-2 components already in the features: block of class fractions among the k nearest labelled training variants by embedding distance, added on top of both blocks; cells macro-F1, change vs the same models without it):

| block | ExtraTrees | RandomForest | CatBoost |
|---|---|---|---|
{er}

For ExtraTrees this is noise (the 10-nearest same-subunit block looked like +0.003 on seeds 0–9 and was −0.001 on seeds 10–19). CatBoost does gain from the 10-nearest same-subunit block on both seed sets (+0.003, +0.007), but it stays behind ExtraTrees, so the final model does not use it.

**Table 8 — the same models on the original 763 rows only** (the table of Runs 45–57, with the seven label corrections of Run 58; 20 seeds; macro / micro-F1). The 180 rows added later are in neither the training nor the test folds.

| features | ExtraTrees leaf 3 | ExtraTrees leaf 2 (final) |
|---|---|---|
{o7}

The 3-D block adds +0.005 / +0.006 here too (paired p = {o7p:.3f} for leaf 2), so the gain does not depend on the newly added rows.

**Controls.** (a) With the labels shuffled *within each subunit* (12 shuffles, ExtraTrees) the 3-D block adds nothing ({sh['seq'].mean():.3f} → {sh['seq+sp'].mean():.3f}, p = {paired_greater(sh['seq+sp'], sh['seq'])[1]:.2f}), so it cannot be reading labels back out of the features. (b) The distance matrix is computed from structures alone and the test file `tests/test_spatial_encoding.py` checks the same leakage rules as for the sequence block (own label never used, test labels never used, other subunits never counted). (c) Like the sequence block, the block needs labelled variants of the *same subunit* nearby: it cannot help a subunit with no labelled variants, and part of its benefit comes from neighbours that were measured in the same study, so the number above is the expected score for variants resembling those already in the table, not for a brand-new subunit or study. Leave-one-subunit-out (final ExtraTrees, 6 seeds) makes this concrete: {np.array(LG['base'])[:,0].mean():.3f} macro / {np.array(LG['base'])[:,1].mean():.3f} micro with the 82 base features, and {np.array(LG['blocks'])[:,0].mean():.3f} / {np.array(LG['blocks'])[:,1].mean():.3f} *with* the two blocks — for a subunit with no labelled variants the blocks carry no information and the model, trained on rows whose blocks were informative, does slightly worse. For a subunit absent from the table, use the base model.

**Code.** `vep_nachr2/features/spatial_encoding.py` (`structure_distance_matrix`, `spatial_encoding`); `scripts/predict_variants.py` now uses both blocks.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
