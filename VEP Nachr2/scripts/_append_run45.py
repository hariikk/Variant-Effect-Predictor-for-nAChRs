# -*- coding: utf-8 -*-
"""Append Run 45 (paper-grouped CV + ablation, macro AND micro F1) to results.ipynb.

Tables are generated from results/paper_cv/*.csv so the notebook shows numbers, not code.
Run from "VEP Nachr2":  python scripts/_append_run45.py
"""
import sys

import nbformat
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
NB = "results.ipynb"
d = pd.read_csv("results/paper_cv/paper_cv_summary_all.csv")
s = pd.read_csv("results/paper_cv/paper_cv_stats.csv")
MODELS = [("random_forest", "RF"), ("catboost", "CatBoost")]


def row(cond, m):
    return d[(d.condition == cond) & (d.model == m)].iloc[0]


def pm(r, k):
    return f"{r[k + '_mean']:.4f} ± {r[k + '_std']:.4f}"


def stat(cond, m, met):
    x = s[(s.condition == cond) & (s.model == m) & (s.metric == met)]
    return (float(x.delta_vs_baseline.iloc[0]), float(x.p_one_sided.iloc[0])) if len(x) else (None, None)


# ---- Table A: protocol ladder -------------------------------------------------
LADDER = [
    ("standard | raw 799 | 82-feat baseline", "standard CV, raw 799 (old headline)"),
    ("standard | 763 deduped | 82-feat baseline", "standard CV, deduped 763"),
    ("paper | 82-feat baseline", "**paper-grouped CV, deduped 763 (new headline)**"),
    ("gene-grouped | 763 deduped | 82-feat baseline", "gene-grouped CV, deduped 763"),
]
tA = ["| protocol | model | macro-F1 | micro-F1 | MCC | F1 LOF | F1 NNE | F1 GOF |",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
for cond, label in LADDER:
    for m, mn in MODELS:
        r = row(cond, m)
        tA.append(f"| {label} | {mn} | {pm(r, 'macro_f1')} | {pm(r, 'micro_f1')} | {r['mcc_mean']:.4f} | "
                  f"{r['f1_LOF_mean']:.3f} | {r['f1_No net effect_mean']:.3f} | {r['f1_GOF_mean']:.3f} |")

# ---- Table B: gene-context arms ----------------------------------------------
BASE = "paper | 82-feat baseline"
ARMS = ["paper | + GO", "paper | + tissue", "paper | + PPI", "paper | + GO + tissue + PPI"]
tB = ["| arm (paper-grouped CV) | model | macro-F1 | Δ macro | p (macro) | micro-F1 | Δ micro | p (micro) |",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
for m, mn in MODELS:
    r = row(BASE, m)
    tB.append(f"| 82-feat baseline | {mn} | {pm(r, 'macro_f1')} | — | — | {pm(r, 'micro_f1')} | — | — |")
for cond in ARMS:
    for m, mn in MODELS:
        r = row(cond, m)
        dM, pM = stat(cond, m, "macro_f1")
        dm, pmi = stat(cond, m, "micro_f1")
        tB.append(f"| {cond.replace('paper | ', '')} | {mn} | {pm(r, 'macro_f1')} | {dM:+.4f} | {pM:.3f} | "
                  f"{pm(r, 'micro_f1')} | {dm:+.4f} | {pmi:.3f} |")

# ---- Table C: drop-one ablation ----------------------------------------------
GROUPS = ["physicochemical", "substitution", "positional", "conservation", "structural_core",
          "esm2", "esm_embeddings", "gating", "allosteric_interaction"]
NF = {"physicochemical": 24, "substitution": 3, "positional": 20, "conservation": 3, "structural_core": 7,
      "esm2": 2, "esm_embeddings": 16, "gating": 3, "allosteric_interaction": 4}
tC = ["| dropped group (n features) | model | macro-F1 | Δ macro (drop − full) | micro-F1 | Δ micro (drop − full) | verdict |",
      "|---|---|---:|---:|---:|---:|---|"]
for m, mn in MODELS:
    r = row(BASE, m)
    tC.append(f"| *none (82-feat full)* | {mn} | {pm(r, 'macro_f1')} | — | {pm(r, 'micro_f1')} | — | — |")
for g in GROUPS:
    for m, mn in MODELS:
        cond = f"paper | drop_{g}"
        r = row(cond, m)
        dM, pM = stat(cond, m, "macro_f1")
        dm, _ = stat(cond, m, "micro_f1")
        if dM > 0.01:
            v = "dropping *helps*"
        elif dM < -0.005 and pM < 0.05:
            v = "load-bearing"
        elif dM < -0.005:
            v = "hint only (ns)"
        else:
            v = "neutral"
        tC.append(f"| {g} ({NF[g]}) | {mn} | {pm(r, 'macro_f1')} | {dM:+.4f} | {pm(r, 'micro_f1')} | {dm:+.4f} | {v} |")

head = f"""## Run 45: leakage-free validation (paper-grouped CV) + feature-group ablation — the honest number is ~0.47, not ~0.64

**Why.** An Opus review of the 799-row data found that predicting each row's PMID-majority label gets **80.7 %** accuracy
(gene-majority: 55 %), NNE comes from only 53 papers, and 40 duplicate variant keys (13 label-conflicting, 30 rows) straddle train/test.
Standard `StratifiedKFold` plus gene identity can therefore reward recognising a *paper's habits*. This run rebuilds the validation.

**Changes.** (1) `dedupe_variants`: 799 → **763** rows (15 rows from 7 within-species label-conflicting keys dropped → `results/paper_cv/dedupe_conflicts_for_review.csv`;
21 consistent duplicates collapsed). (2) `cv_mode="paper"`: groups = connected components over shared PMIDs (multi-PMID cells linked) + identical variant key
→ 118 groups, largest 106 rows; used for the outer split **and** the inner HP-tuning split. (3) **micro-F1 is now reported for every run** (micro-F1 = accuracy for single-label
multi-class, so it leans toward LOF; macro-F1 stays primary).

**Setup.** 82-feature baseline, RF + CatBoost, **5 seeds × 10 Optuna trials** (reduced from the usual 10 × 15 to finish in hours; p-values are paired-by-seed and optimistic).
*(raw: `results/paper_cv/paper_cv_summary_all.csv`, `paper_cv_perseed_*.json`, `paper_cv_stats.csv`)*

### A. Protocol ladder (same features, same models)

"""
tailA = """

### B. Gene-context features (GO / tissue / PPI) under the paper-grouped protocol

Δ = arm − paper-grouped baseline; p = one-sided paired t-test across the 5 seeds (H1: arm > baseline).

"""
tailB = """

### C. Drop-one feature-group ablation (paper-grouped CV, 82-feature baseline)

Δ = (macro or micro F1 with the group removed) − (full 82-feature model). **Negative = the group helps; positive = removing it helps.**

"""
cells = [nbformat.v4.new_markdown_cell(head + "\n".join(tA) + tailA + "\n".join(tB) + tailB + "\n".join(tC))]

take = """### Run 45 takeaways

1. **Standard CV was inflated by ~0.15–0.17 macro-F1 from paper/duplicate leakage.** RF 0.628 → 0.474 and CatBoost 0.626 → 0.458 when the same 763 rows are
   split by paper. Micro-F1 falls the same way (0.657 → 0.519 / 0.647 → 0.503). Dedupe alone costs only ~0.01 — the damage is paper-level, not duplicate-row-level.
2. **The paper-grouped number now matches the unseen-gene number** (RF 0.474 vs 0.479; CatBoost 0.458 vs 0.499). The headline gene-aware ~0.64 was mostly the model recognising which
   paper/gene a variant came from. **Report ~0.46–0.47 macro-F1 / ~0.50–0.52 micro-F1 as the honest performance.** NNE collapses hardest (F1 ~0.58 → 0.34–0.36).
3. **GO / tissue / PPI: no robust gain.** RF is flat-to-negative on every arm (−0.005 to −0.015). CatBoost gains with GO (+0.022 macro, p = 0.0001; +0.012 micro, p = 0.023) and all three
   (+0.017, p = 0.011) but not with tissue/PPI alone, and the two models disagree — treat as unconfirmed until 10 seeds and a second dataset split agree. The earlier "+0.015" (Run 42) was measured under the leaky protocol.
4. **Ablation: no feature group is load-bearing under paper-grouped CV** (no group has a significant negative Δ). Several groups *hurt*: dropping **physicochemical (24)** raises macro-F1
   (+0.024 RF / +0.019 CatBoost, not significant at 5 seeds) and dropping **ESM-2 embeddings (16)** raises it (+0.010 RF / **+0.015 CatBoost, p ≈ 0.02 two-sided**; micro +0.008 for both).
   Gating / allosteric / conservation / structural / substitution / positional / ESM-2 scores are all within ±0.014 (noise). With 763 rows, 82 features is too many; the signal is mostly the few
   low-dimensional features, and the earlier gating "win" (Run 27) is not detectable under the honest protocol (drop-gating Δ −0.009 RF / −0.003 CatBoost, both ns).
5. **Next:** (a) test a *combined* drop of physicochemical + ESM embeddings (a ~42-feature model) at 10 seeds; (b) re-check every earlier positive (species augmentation, GO) under `cv_mode="paper"`;
   (c) report binary GOF/LOF as the primary result next to 3-class, since NNE is assay-confounded (TEVC 176/454 NNE vs patch-clamp 5/92); (d) resolve the 15 conflicting rows in
   `dedupe_conflicts_for_review.csv` by hand.
"""
cells.append(nbformat.v4.new_markdown_cell(take))

nb = nbformat.read(NB, as_version=4)
before = len(nb.cells)
nb.cells.extend(cells)
nbformat.write(nb, NB)
print(f"appended {len(cells)} cells ({before} -> {len(nb.cells)})")
