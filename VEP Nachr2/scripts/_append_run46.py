# -*- coding: utf-8 -*-
"""Append Run 46 (leak diagnosis, random-CV arms, ENaC repo cross-check) to results.ipynb.
Run from "VEP Nachr2":  python scripts/_append_run46.py
Inputs: results/paper_cv/*, scratchpad diag_out.json (copied to results/paper_cv/leak_diagnosis.json),
        VEP-ENAC-upstream/results/our_check_*/per_fold.csv
"""
import ast, glob, json, sys
import nbformat, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
NB = "results.ipynb"
ENAC = "../VEP-ENAC-upstream/results"
rows = pd.concat([pd.read_csv(f) for f in glob.glob("results/paper_cv/paper_cv_summary_p*.csv")]).drop_duplicates(["condition", "model"])
ps = {}
for f in glob.glob("results/paper_cv/paper_cv_perseed*.json"):
    ps.update(json.load(open(f)))
M = [("random_forest", "RF"), ("catboost", "CatBoost")]
def R(c, m): return rows[(rows.condition == c) & (rows.model == m)].iloc[0]
def paired(c, base, m):
    a, b = np.array(ps[f"{c}|{m}"]["macro_f1"]), np.array(ps[f"{base}|{m}"]["macro_f1"])
    t = stats.ttest_rel(a, b, alternative="greater")
    return float((a - b).mean()), float(t.pvalue)

# Table 1: random (standard) CV arms
SB, PB = "standard | 763 deduped | 82-feat baseline", "paper | 82-feat baseline"
t1 = ["| arm (random CV, 763 rows, 5 seeds) | model | macro-F1 | micro-F1 | F1 LOF | F1 NNE | F1 GOF | Δ macro vs baseline | paired p (1-sided) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for lab, c in [("82-feat baseline", SB), ("+ GO", "standard | + GO"), ("+ tissue", "standard | + tissue"), ("+ PPI", "standard | + PPI"), ("+ GO + tissue + PPI", "standard | + GO + tissue + PPI")]:
    for m, mn in M:
        r = R(c, m)
        d, p = (None, None) if c == SB else paired(c, SB, m)
        t1.append(f"| {lab} | {mn} | {r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f} | {r.micro_f1_mean:.4f} ± {r.micro_f1_std:.4f} | {r.f1_LOF_mean:.3f} | {r['f1_No net effect_mean']:.3f} | {r.f1_GOF_mean:.3f} | " + ("—" if d is None else f"{d:+.4f}") + " | " + ("—" if p is None else f"{p:.4f}") + " |")
# Table 2: random vs paper side by side
t2 = ["| arm | model | macro random CV | macro paper CV | gap (random − paper) | micro random | micro paper |", "|---|---|---:|---:|---:|---:|---:|"]
for lab, cs, cp in [("82-feat baseline", SB, PB), ("+ GO", "standard | + GO", "paper | + GO"), ("+ tissue", "standard | + tissue", "paper | + tissue"), ("+ PPI", "standard | + PPI", "paper | + PPI"), ("+ GO + tissue + PPI", "standard | + GO + tissue + PPI", "paper | + GO + tissue + PPI")]:
    for m, mn in M:
        a, b = R(cs, m), R(cp, m)
        t2.append(f"| {lab} | {mn} | {a.macro_f1_mean:.4f} | {b.macro_f1_mean:.4f} | {a.macro_f1_mean - b.macro_f1_mean:+.3f} | {a.micro_f1_mean:.4f} | {b.micro_f1_mean:.4f} |")
# Table 3: leak diagnosis
D = json.load(open("results/paper_cv/leak_diagnosis.json"))
t3 = ["| split / grouping (RF, 82 feats, 763 rows, 5 seeds, fixed HPs) | macro-F1 | micro-F1 | F1 LOF | F1 NNE | F1 GOF |", "|---|---:|---:|---:|---:|---:|"]
names = {"standard": "random 5-fold", "variant key only": "group = identical variant", "PMID only": "group = PMID", "paper+variant (headline)": "group = PMID + variant (headline)", "gene+position": "group = gene + position (same residue)", "gene": "group = gene"}
for k, v in D["ladder"].items():
    t3.append(f"| {names[k]} | {v['macro']:.3f} | {v['micro']:.3f} | {v['lof']:.3f} | {v['nne']:.3f} | {v['gof']:.3f} |")
t4 = ["| baseline / probe | macro-F1 random | macro-F1 paper-grouped |", "|---|---:|---:|"]
H = "paper+variant (headline)"
pairs = [("always LOF", D["baselines"]["always majority (LOF) | standard"]["macro"], D["baselines"][f"always majority (LOF) | {H}"]["macro"]),
         ("gene majority", D["baselines"]["gene majority | standard"]["macro"], D["baselines"][f"gene majority | {H}"]["macro"]),
         ("nearest-position neighbour, same gene (no ML)", D["baselines"]["nearest-position neighbour (same gene) | standard"]["macro"], D["baselines"][f"nearest-position neighbour (same gene) | {H}"]["macro"]),
         ("RF on gene one-hot only", D["probes"]["gene one-hot only | standard"]["macro"], D["probes"][f"gene one-hot only | {H}"]["macro"]),
         ("RF on position only", D["probes"]["position only | standard"]["macro"], D["probes"][f"position only | {H}"]["macro"]),
         ("RF on gene + position only", D["probes"]["gene + position | standard"]["macro"], D["probes"][f"gene + position | {H}"]["macro"]),
         ("RF on full 82 features", D["probes"]["full 82 feats | standard"]["macro"], D["probes"][f"full 82 feats | {H}"]["macro"]),
         ("RF, labels shuffled (pipeline-leak check, expect chance)", D["permutation"]["standard"]["macro"], D["permutation"][H]["macro"])]
for n, a, b in pairs: t4.append(f"| {n} | {a:.3f} | {b:.3f} |")
E, S = D["exposure_standard"], D["exposure_paper"]
t5 = ["| exposure of test rows to training data | random 5-fold | paper-grouped |", "|---|---:|---:|",
      f"| has a row from the same PMID in train | {E['same_paper']:.1%} | {S['same_paper']:.1%} |",
      f"| has a row at the same gene + position in train | {E['same_genepos']:.1%} | {S['same_genepos']:.1%} |"]
# Table 6: ENaC cross-check
t6 = ["| ENaC repo splitter | training set | macro-F1 | micro-F1 | F1 LoF | F1 NnE | F1 GoF |", "|---|---|---:|---:|---:|---:|---:|"]
for s, lab in [("plain", "plain StratifiedKFold"), ("position_ssp", "group = species+subunit+position (their default)"), ("pmid", "group = PMID")]:
    d = pd.read_csv(f"{ENAC}/our_check_{s}/per_fold.csv")
    for c in ["human_only", "mixed", "mouse_only"]:
        g = d[d.condition == c]
        pc = np.array([ast.literal_eval(x) for x in g.per_class_f1]).mean(0)
        t6.append(f"| {lab} | {c} | {g.macro_f1.mean():.3f} ± {g.macro_f1.std():.3f} | {g.accuracy.mean():.3f} | {pc[0]:.3f} | {pc[1]:.3f} | {pc[2]:.3f} |")

md = f"""## Run 46 — Why is random-CV 0.63 not trustworthy? Leak diagnosis, random-CV arms, ENaC cross-check (2026-12-09)

Setup: deduped 763 rows, RF/CatBoost, 5 seeds. Tables 1–2 use nested Optuna (10 trials); Tables 3–5 use a fixed RF (300 trees, balanced_subsample), no tuning, because they compare splitters, not models. micro-F1 = accuracy.

**What the model is given:** no PMID, DOI, technique or pathology. Species (3 one-hot) and gene (16 one-hot) ARE features, and so are position, wild-type/mutant residue properties and ESM-2. The model cannot read the paper, but gene + position + species identify the study almost uniquely (a study usually probes one gene, one region, one species).

### Table 1 — random (standard) CV with the GO/tissue/PPI arms
{chr(10).join(t1)}

### Table 2 — same arms, random CV vs paper-grouped CV
{chr(10).join(t2)}

### Table 3 — what each grouping removes (fixed RF)
{chr(10).join(t3)}

### Table 4 — no-ML baselines, probes and the shuffled-label check
{chr(10).join(t4)}

### Table 5 — how much training data each test row can "see"
{chr(10).join(t5)}

### Table 6 — ENaC repo (alexander-hagg/VEP, commit 9e7ecaa) run through its own pipeline
RF + combined encoding, cost_sensitive, 5 outer × 3 inner folds, 10 Optuna trials, 5 seeds (25 fold-evaluations per cell; ~14 test rows per fold, so SD ≈ 0.1). Their README default splitter is `position_ssp`.
{chr(10).join(t6)}

### Takeaways
- Random-CV GO/tissue/PPI arms: all within ~+0.01 for both models, only the 3-arm combination reaches ≈ +0.02 (see Table 1 p-values). The paper-CV gap of ≈ 0.16–0.19 is the same for every arm (Table 2): the extra features do not change how much of the score is study recognition.
- Table 3: removing identical-variant duplicates does nothing; removing same-paper siblings is the whole drop (0.629 → 0.487); removing the same residue alone already costs 0.06 (0.629 → 0.569).
- Table 4: a one-line nearest-position rule reaches 0.56 under random CV and 0.41 under paper CV; gene+position alone gives 0.58 → 0.42. Full features add only ≈ +0.05 over that naive floor under paper CV. Shuffled labels give chance (0.31/0.30), so there is no code-level leak.
- Table 6: on ENaC (71 human variants) every cell is within noise of every other (SD ≈ 0.1 per fold), so this data set cannot show or rule out the same effect; their own default already groups by position. Our runs score lower than their README headline (0.51–0.55) because the headline is the best of 50 configurations and uses the NoPhysChem feature set; we ran one generic RF configuration.
"""
nb = nbformat.read(NB, as_version=4)
b = len(nb.cells)
nb.cells.append(nbformat.v4.new_markdown_cell(md))
nbformat.write(nb, NB)
print("appended", b, "->", len(nb.cells))
