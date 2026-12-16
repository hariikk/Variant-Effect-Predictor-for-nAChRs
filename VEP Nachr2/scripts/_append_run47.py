# -*- coding: utf-8 -*-
"""Append Run 47 (Cys-loop GABRB3 augmentation + PubTator discovery) to results.ipynb. Run from "VEP Nachr2"."""
import glob, json, sys
import nbformat, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
d = pd.concat([pd.read_csv(f) for f in glob.glob("results/cysloop_aug/cysloop_summary_p*.csv")])
ps = {}
for f in glob.glob("results/cysloop_aug/cysloop_perseed_p*.json"):
    ps.update(json.load(open(f)))
aug = pd.read_csv("data/raw/cysloop_aug.csv")
BASE = "baseline (no aug)"
t = ["| training set (test = the same 763 gold rows, paper-grouped CV, 5 seeds) | model | macro-F1 | micro-F1 | F1 LOF | F1 NNE | F1 GOF | Δ macro | paired p (1-sided) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for c in [BASE, "+ strict aug (identical wt / core alignment)", "+ all mapped aug"]:
    for m, mn in [("random_forest", "RF"), ("catboost", "CatBoost")]:
        r = d[(d.condition == c) & (d.model == m)].iloc[0]
        if c == BASE:
            dl = p = "—"
        else:
            a, b = np.array(ps[f"{c}|{m}"]["macro_f1"]), np.array(ps[f"{BASE}|{m}"]["macro_f1"])
            dl, p = f"{(a - b).mean():+.4f}", f"{stats.ttest_rel(a, b, alternative='greater').pvalue:.3f}"
        t.append(f"| {c} (+{int(r.n_aug)} rows) | {mn} | {r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f} | {r.micro_f1_mean:.4f} ± {r.micro_f1_std:.4f} | {r.f1_LOF_mean:.3f} | {r['f1_No net effect_mean']:.3f} | {r.f1_GOF_mean:.3f} | {dl} | {p} |")
q = aug.groupby(["map_quality", "effect"]).size().unstack(fill_value=0)
t2 = ["| mapping quality | n rows | GOF | LOF | NNE |", "|---|---:|---:|---:|---:|"]
for k, r in q.iterrows():
    t2.append(f"| {k} | {int(r.sum())} | {int(r.get('GOF', 0))} | {int(r.get('LOF', 0))} | {int(r.get('No net effect', 0))} |")
h = pd.read_csv("results/discovery/pubtator_unique.csv", dtype={"pmid": str})
c = pd.read_csv("results/discovery/candidate_papers_scored.csv", dtype={"pmid": str})
md = f"""## Run 47 — Cys-loop homolog augmentation (GABRB3) and PubTator literature discovery (2026-12-09)

### A. GABRB3 → nAChR training-only augmentation
Source: Absalom et al. 2022 Nat Commun (PMID 35383156) Supplementary Data 1, per-variant "Functional consequence" (GABRB3 numbering verified against UniProt P28472: 53/53 wild-type residues match). 53 unique missense variants (23 LOF, 20 GOF, 10 neutral = NNE) → global BLOSUM62 alignment onto the best-scoring nAChR reference (CHRNA9; score 153 vs 121 for the next) → 49 rows kept (wt ≠ mt). The nAChR wild-type residue at the aligned position replaces the GABRB3 one. The 16 gene one-hot columns of augmentation rows are zeroed so they cannot shift any nAChR gene prior. Augmentation rows are in every outer and inner training set and never in any test or inner-validation fold (`aug_mask` in `nested_cross_validation`; asserted per run). Alignment quality is poor at ≈ 22% identity: only 16 rows have an identical wild-type residue and 2 more pass a windowed-identity check.

{chr(10).join(t2)}

{chr(10).join(t)}

### B. PubTator 3 discovery pass (@GENE_CHRN* AND @VARIANT AND functional-assay terms, 16 genes)
- {len(h)} unique PMIDs returned; only {int(h.seen.sum())} were already in our screened set (2,136 PMIDs found in datascraper/data_curation files) and {int((~h.seen).sum())} were new.
- Recall check: of the 214 PMIDs already in the final dataset, only 20 (9%) are returned by this query. PubTator's gene tagging misses most older/variant-numbering-specific papers, so this route is a weak discovery tool.
- Precision of the new hits is low: most are papers on other genes (MUSK, GLRA2, epilepsy panels) that mention a CHRN gene in passing. After abstract scoring: **17 tier-A candidates** (nAChR in text + substitution notation) and **7 tier-B cys-loop homolog papers** (GlyR α2, GLRB, GABRB3 N328D, GABRG2, GABRA1 …). Ranked list with clickable PMID/DOI: `results/discovery/candidate_papers.xlsx`.

### Takeaways
- GABRB3 augmentation: a possible small gain with the 18 best-aligned rows (RF +0.017, CatBoost +0.005), none at 49 rows (RF +0.007, CatBoost −0.001). With 5 seeds and a paired t-test these are within noise (see p-values); alignment at ≈ 22% identity is the limiting factor. Not worth scaling up with this alignment method.
- Discovery: the earlier 5,000-paper keyword screening already covers most of what PubTator finds; the new yield is ≈ 17 papers to read by hand plus 7 cys-loop papers.
"""
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells.append(nbformat.v4.new_markdown_cell(md))
nbformat.write(nb, "results.ipynb")
print("ok", len(nb.cells))
print("\n".join(t))
