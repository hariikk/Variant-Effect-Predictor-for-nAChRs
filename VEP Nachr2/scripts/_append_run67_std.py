# -*- coding: utf-8 -*-
import json, numpy as np, nbformat, sys, pandas as pd
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
R = lambda f: json.load(open(f"results/{f}.json"))
PO0, PO1, SW, SS, LC = R("pore_interaction_s0"), R("pore_interaction_s10"), R("swap_hier_s0"), R("subst_species_s0"), R("learning_curve_s0")
CN0, CN1, MS = R("chem_neighbours_s0"), R("chem_neighbours_s10"), R("model_side_s0")
PV0, PV1, PC, LP = R("provenance_s0"), R("provenance_s10"), R("provenance_checks"), R("logo_provenance")
GA, GC0, GC1, HN, SB, SH = R("group_ablation_s0"), R("group_ablation_combo_s0"), R("group_ablation_combo_s10"), R("homolog_neighbours_s0"), R("subagging_s0"), R("subagging_hi_s0")
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 67 ")]
HDR = "| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change in macro-F1 | p-value |\n|---|---|---|---|---|---|---|---|---|"
def table(D, arms, ref="ref", labels=None):
    b = np.array(D[ref]); out = [HDR]
    for k in arms:
        a = np.array(D[k]); lab = (labels or {}).get(k, "reference" if k == "ref" else k)
        if k == ref: out.append(f"| {lab}{'' if lab.endswith('(reference)') else ' (reference)'} | {a[:,0].mean():.4f} | {a[:,1].mean():.4f} | {a[:,1].mean():.4f} | {a[:,3].mean():.3f} | {a[:,2].mean():.3f} | {a[:,4].mean():.3f} | | |")
        else: out.append(f"| {lab} | {a[:,0].mean():.4f} | {a[:,1].mean():.4f} | {a[:,1].mean():.4f} | {a[:,3].mean():.3f} | {a[:,2].mean():.3f} | {a[:,4].mean():.3f} | {a[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(a[:,0], b[:,0])[1]:.3f} |")
    return "\n".join(out)
t1 = table(PO0, list(PO0)); t1b = table(PO1, list(PO1))
t2 = table(SW, list(SW)); t5 = table(CN0, list(CN0)); t5b = table(CN1, list(CN1)); t6 = table(MS, list(MS), ref="ET500"); t7 = table(GA, list(GA)); t7b = table(GC1, list(GC1)); t8 = table({k: v for k, v in HN.items() if not k.startswith("a7|")}, [k for k in HN if not k.startswith("a7|")], ref="none"); t10 = table(PV0, list(PV0)); t10b = table(PV1, list(PV1)); PCT = {k: v for k, v in PC.items() if k != "per_species"}; t11a = table(PCT, ["orig_ref", "orig_prov"], ref="orig_ref", labels={"orig_ref": "original 763 rows, 20 seeds: without provenance", "orig_prov": "original 763 rows, 20 seeds: + provenance", "full_ref": "943 rows: without provenance", "full_prov": "943 rows: + provenance", "shuffled": "943 rows: + provenance shuffled within each subunit (mean of 3 shuffles)", "nosp_ref": "943 rows, species flag removed: without provenance", "nosp_prov": "943 rows, species flag removed: + provenance"}); t11b = table(PCT, ["full_ref", "full_prov", "shuffled"], ref="full_ref", labels={"orig_ref": "original 763 rows, 20 seeds: without provenance", "orig_prov": "original 763 rows, 20 seeds: + provenance", "full_ref": "943 rows: without provenance", "full_prov": "943 rows: + provenance", "shuffled": "943 rows: + provenance shuffled within each subunit (mean of 3 shuffles)", "nosp_ref": "943 rows, species flag removed: without provenance", "nosp_prov": "943 rows, species flag removed: + provenance"}); t11c = table(PCT, ["nosp_ref", "nosp_prov"], ref="nosp_ref", labels={"orig_ref": "original 763 rows, 20 seeds: without provenance", "orig_prov": "original 763 rows, 20 seeds: + provenance", "full_ref": "943 rows: without provenance", "full_prov": "943 rows: + provenance", "shuffled": "943 rows: + provenance shuffled within each subunit (mean of 3 shuffles)", "nosp_ref": "943 rows, species flag removed: without provenance", "nosp_prov": "943 rows, species flag removed: + provenance"}); t11 = t11a + chr(10) + chr(10).join(t11b.split(chr(10))[2:]) + chr(10) + chr(10).join(t11c.split(chr(10))[2:]); ps = PC["per_species"]; pst = chr(10).join(f"| {lab} | {ps[k]['human']:.3f} | {ps[k]['mouse']:.3f} | {ps[k]['rat']:.3f} |" for k, lab in (("full_ref", "reference (species flag kept)"), ("full_prov", "+ provenance (species flag kept)"), ("nosp_ref", "species flag removed"), ("nosp_prov", "species flag removed + provenance"))); t12 = table(LP, list(LP), ref="82 base features"); SBall = SB | {k: v for k, v in SH.items() if not k.startswith("full")}; t9 = table(SBall, list(SBall), ref="full train (reference)"); t3 = table(SS, list(SS))
lc = "\n".join(f"| {int(float(f)*100)}% | {np.mean(np.array(v['all'])[:,0]):.4f} | {np.mean(np.array(v['all'])[:,1]):.4f} | {np.mean(np.array(v['all'])[:,1]):.4f} | {np.mean(np.array(v['all'])[:,3]):.3f} | {np.mean(np.array(v['all'])[:,2]):.3f} | {np.mean(np.array(v['all'])[:,4]):.3f} | {np.mean(v['human']):.3f} | {np.mean(v['mouse']):.3f} | {np.mean(v['rat']):.3f} |" for f, v in LC.items())
au = pd.read_csv("results/label_audit_review.csv", dtype=str).fillna("")
lt = "\n".join(f"| {r['species']} {r['gene']} {r['variant (project numbering)']} | {r['recorded label']} | {r['model predicts']} | {r['PMID']} | {r['what the source says']} | {r['verdict']} |" for _, r in au.iterrows())
md = f"""## Run 67 — Mutation-aware feature ideas, swap statistics, learning curve and a label audit

**Question.** Can the model be made to *understand* the mutation better than the 24 property columns, BLOSUM62, Grantham and the ESM-2 mutation score already let it? Four feature ideas and four model-side screens were run on top of the final model of Run 66 (82 base features + sequence-window block + 3-D block, ExtraTrees 500 trees, `min_samples_leaf=2`). Protocol: v3 table (943 rows), standard stratified 5-fold CV, 10 seeds (0–9), paired one-sided t-test over seeds against the reference row. The always-LOF baseline is 0.223 macro / 0.502 micro. Micro-F1 and accuracy are the same number for a single-label problem.

**A pitfall found on the way (applies to any "label rate of a group" feature).** A leave-one-out label rate over a *large shared group* (for example "all rows outside the pore", or all rows with the same swap) lets the trees decode a row's own label: the encoded fraction moves in the opposite direction to the row's own label, so the model learns the leak in training and loses it at test time. The first run of the prime-position label rate dropped macro-F1 by 0.02–0.10 for this reason. Every label-rate feature below is therefore built from **inner out-of-fold encodings** inside each training fold (`scripts/screen_arms.py`); the test rows use only the training rows of the fold. (The neighbour blocks of Runs 54/66 are not affected, because their neighbour sets differ from row to row.)

**Idea 1 — pore-lining (M2) position × change of chemistry.** Prime numbering from the α7 frame (9′ = α7 L270, 0′ = 261) through the universal-position map; pore-facing primes −1, 2, 6, 9, 13, 16, 20. Only 82 of 943 rows lie in M2, but 13 of the 15 rows at 9′ and 13 of the 14 at 13′ are GOF. Features: in-M2 flag, prime, pore-face flag, distance to the nearest pore-facing ring, helical phase; interactions pore-face × (Δhydrophobicity, Δpolarity, Δvolume, Δcharge, polar gain) and the same for the whole M2 window; buried-fraction × Δ-chemistry; in-fold label rate per prime position.

**Table 1 — idea 1, seeds 0–9**

{t1}

Fresh seeds 10–19 for the three arms that were not negative:

{t1b}

Nothing is significant, and the one arm that is positive on both seed sets (interactions only, +0.003 / +0.002) is far from p = 0.05. The trees already find the pore rings from the neighbour blocks and the property columns.

**Idea 2 — hierarchical label rate of the swap** (exact swap → class pair → gene family → prior; in-fold, inner out-of-fold).

**Table 2 — idea 2, seeds 0–9**

{t2}

Every arm is neutral or worse; the exact-swap rate alone is +0.0001.

**Idea 3 — explicit amino-acid identity and the species flag (label-free columns, no encoding).**

**Table 3 — seeds 0–9**

{t3}

Wild-type/mutant letters, class pairs and swap flags add nothing: the property columns already let the trees rebuild them. The species flag, in contrast, is worth 0.020 macro-F1 when removed (p = 1.000 that dropping it is better). It is not a leak (the species of a query is known), but it mostly tells the model how often each species' papers report "no net effect" (rat 49 %, mouse 31 %, human 16 % of rows), so it reflects assay and reporting habits as much as biology.

**Idea 4 — chemistry-matched neighbours.** A labelled training variant counts as a neighbour exactly as in Runs 54/66 (same subunit within ±5 residues, or ≤10 Å in 3-D and >5 residues apart), but its vote is weighted by how similar its *change of chemistry* is to the query's (Gaussian kernel on the standardised Δhydrophobicity, Δvolume, Δcharge, Δpolarity and BLOSUM; width σ). A second version looks at the same aligned position (α7 frame, |ΔU| ≤ 1) in the *other* subunits. 7 columns per block (kernel-weighted class fractions, log total weight, best-match weight per class).

**Table 4 — idea 4, seeds 0–9**

{t5}

Fresh seeds 10–19 for the two arms that were not clearly negative:

{t5b}

Adding a second sequence-window block on top of the first one hurts (−0.014): more correlated columns dilute the ones that work. The 3-D-only version is +0.003 on seeds 0–9 and +0.001 on seeds 10–19 (not significant).

**Model side — more trees, sample weights and soft-vote ensembles** (all on identical in-fold features; seeds 0–9). `ETw` = ExtraTrees without class weights but with each species × class cell weighted by its inverse frequency.

**Table 5 — model side**

{t6}

ExtraTrees alone is best; averaging it with RandomForest or CatBoost, which are weaker on these features, lowers the score, and species × class weights hurt.

**Leave-one-feature-group-out.** Each of the 12 feature groups of the 82 base columns is removed in turn (the neighbour blocks stay).

**Table 6 — group ablation, seeds 0–9**

{t7}

Removing any group changes macro-F1 by at most 0.005 either way: the largest losses are the subunit one-hots (−0.005), BLOSUM/Grantham (−0.0035) and conservation (−0.002). The three small positive changes (wild-type properties +0.0027, ESM-2 effect +0.0015, structure +0.0013) were combined and re-run on fresh seeds 10–19; on those seeds the best combination is +0.0025 (p = 0.23), so no group is noise worth removing.

{t7b}

**Homolog rows as neighbour label sources.** The 51 verified GABRB3 / GlyR rows mapped onto CHRNA7 (Run 48) act only as extra labelled neighbours for CHRNA7 queries in both blocks; they are never test rows and never ExtraTrees training rows.

**Table 7 — homolog neighbours, seeds 0–9**

{t8}

**Sub-bagging.** The pooled 20-seed ensemble of Run 66 (0.710) is higher than any single model (0.696). Is that a deployable gain? Inside each training fold, M ExtraTrees members are trained on random subsamples (fraction f) of the training rows, each with its own in-fold encodings, and their probabilities are averaged.

**Table 8 — sub-bagging, seeds 0–9**

{t9}

Averaging many members does not beat one model trained on all the training rows: what members gain from averaging they lose from seeing fewer rows (the learning curve below is steep). The pooled-ensemble number therefore reflects averaging over differently-split partitions of the same 943 rows and should not be read as the expected score of a single deployed model (about 0.70 macro / 0.72 micro).

**Provenance columns — a caution, not a recommendation.** Five label-free columns describe *how a variant was studied* rather than what it does: assay class (two-electrode voltage clamp / patch or single-channel / other / both; from the technique string) and whether the variant carries a disease annotation (239 of 943 rows). Nothing about the label of a row is used.

**Table 9 — provenance columns, seeds 0–9**

{t10}

Fresh seeds 10–19:

{t10b}

**Table 10 — controls (original 763 rows: 20 seeds; others: 10 seeds)**

{t11}

**Table 11 — macro-F1 by species**

| model | human | mouse | rat |
|---|---|---|---|
{pst}

The gain is real in the statistical sense — it holds on fresh seeds and on the original 763 rows, and it disappears when the columns are shuffled within a subunit — and it is larger than anything else tried since Run 66 (+0.018 macro / +0.016 micro). It also explains part of the species flag: without the flag the provenance columns lift the model to 0.710 and the rat score returns to 0.667, so the flag was partly standing in for "TEVC mutagenesis scan versus patient variant". What the columns encode is the literature's reporting pattern: disease-linked variants are rarely "no net effect" (17 of 239 rows, 7 %, against 231 of 704, 33 %, for the others) and voltage-clamp-only studies report many of them (204 of 521 rows, 39 %, against 40 of 364, 11 %, for patch/single-channel-only studies); the NNE-F1 rises by +0.026. For a clinical query the disease flag is a legitimate prior; for a hypothetical variant it is unknown and should be left out. Splitting the disease flag into categories (myasthenic syndromes 100 rows, epilepsy 24, smoking-related 66, other 49) does not help (assay + category: 0.7093, +0.0124 vs 0.7153 for the yes/no flag; `results/provenance_cat_s0.json`), so only the yes/no flag is used, which also keeps the stated mechanism of a syndrome (slow- vs fast-channel) out of the features. Both variants of the model are reported; `scripts/predict_variants.py --provenance` uses them and needs the query columns `assay` and `disease_annotated`.

**Unseen subunit (leave-one-subunit-out, 6 seeds, 82 base features only: the neighbour blocks carry no information for a held-out subunit).**

**Table 12 — leave-one-subunit-out**

{t12}

Unlike the neighbour blocks (which hurt here, Run 66), the provenance columns carry no gene information and lift the held-out-subunit score from 0.503 to 0.546 macro-F1 (NNE-F1 0.447 → 0.538). The unseen-subunit scores remain far below the random-fold scores.

**Learning curve — what is more data worth?** Training rows are subsampled *inside* each fold; every row is still tested (10 seeds; test-set macro-F1 by species in the last three columns).

**Table 13 — score vs fraction of training rows kept**

| training rows kept | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | human macro | mouse macro | rat macro |
|---|---|---|---|---|---|---|---|---|---|
{lc}

Each additional 20 % of the training rows (about 150 rows) adds 0.02–0.03 macro-F1 and the curve has not flattened, with rat rows gaining the most. Collecting verified rows remains worth more than any feature tried since Run 66.

**Label audit.** Nine of 943 rows have a recorded label whose out-of-fold probability (mean of 10 seeds) is below 0.08. Each was read in its source paper (PMC full text; the paper's own numbering is given in the variant column). Five are consistent with the source and are kept; four need a human decision. **No label was changed.** `results/label_audit_review.csv`, `results/label_audit_confident_disagreements.csv`.

**Table 14 — the nine most confidently contradicted labels**

| row | recorded | model | PMID | what the source says | verdict |
|---|---|---|---|---|---|
{lt}

**Code.** `scripts/screen_arms.py` (shared screen with leak-free encodings), `run_cxix_pore_interaction.py`, `run_cxx_swap_hier.py`, `run_cxxii_label_audit_curve.py`, `run_cxxiii_substitution_species.py`, `run_cxxiv_chem_neighbours.py`, `run_cxxv_model_side.py`, `run_cxxvi_group_ablation.py`, `run_cxxvii_homolog_neighbours.py`, `run_cxxviii_subagging.py`, `run_cxxix_provenance.py`, `run_cxxx_provenance_checks.py`, `run_cxxxi_logo_provenance.py` (features in `vep_nachr2/features/provenance.py`, tests in `tests/test_provenance.py`); results in `results/pore_interaction_s0.json`, `pore_interaction_s10.json`, `swap_hier_s0.json`, `learning_curve_s0.json`, `subst_species_s0.json`, `chem_neighbours_s0.json`, `chem_neighbours_s10.json`, `model_side_s0.json`, `group_ablation_s0.json`, `group_ablation_combo_s0.json`, `group_ablation_combo_s10.json`, `homolog_neighbours_s0.json`, `subagging_s0.json`, `subagging_hi_s0.json`, `provenance_s0.json`, `provenance_s10.json`, `provenance_checks.json`, `logo_provenance.json`.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
