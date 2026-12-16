# -*- coding: utf-8 -*-
"""Append Run 58 (final enlarged table v3: new rows, label corrections, numbering recoveries, A/B/C and headline). Standard CV only. Idempotent."""
import json, numpy as np, pandas as pd, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 58 ")]
S = json.load(open("results/plus_p3/summary.json")); H = json.load(open("results/headline_enc_plus3.json")); lc = pd.read_csv("data/raw/new_literature/label_corrections.csv", dtype=str)
n = pd.read_csv("data/raw/new_literature/new_rows_verified.csv", dtype={"pmid": str}); n = n[n.include == True]
abc = []
for mn, nm in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")):
    A, B, C, Co, Cn = (np.array(S[mn][k]) for k in ("A", "B", "C", "Co", "Cn")); d = B[:, 0].mean() - A[:, 0].mean(); p = paired_greater(B[:, 0], A[:, 0])[1]
    abc.append(f"| {nm} | {A[:,0].mean():.4f} / {A[:,1].mean():.4f} | {B[:,0].mean():.4f} / {B[:,1].mean():.4f} | {d:+.4f} (p={p:.3f}) | {C[:,0].mean():.4f} / {C[:,1].mean():.4f} | {Co[:,0].mean():.4f} | {Cn[:,0].mean():.4f} / {Cn[:,1].mean():.4f} |")
hr = []
for k, v in H.items():
    ds, mn, tag = k.split("|"); m, lo, hi = v["mean"], v["lo"], v["hi"]
    hr.append(f"| {dict(ET='ExtraTrees',RF='RandomForest',CB='CatBoost')[mn]} | {'with positional encoding (Run 54)' if tag=='enc' else 'without'} | {m[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {m[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} | {m[5]:.3f} | {m[6]:.3f} |")
b0 = list(H.values())[0]["baseline"]
lcr = "\n".join(f"| {r.species} {r.gene} {r.wt}{r.native_pos}{r.mt} | {r.old_label} → {r.new_label} | [{r.source_pmid}](https://pubmed.ncbi.nlm.nih.gov/{r.source_pmid}/) | {r.evidence} |" for r in lc.itertuples())
hum = n[n.species == "Human"]; mou = n[n.species == "Mouse"]
md = f"""## Run 58 — Final enlarged table (v3): more verified rows, seven label corrections, five numbering recoveries

**What changed since Run 49 (147 new rows).** Starting from the 763 curated rows:

1. **New verified rows from further papers**, found by re-fetching 94 open-access papers whose NCBI XML had no article body (the earlier table scans could not see them; their PMC HTML pages do have the tables): PMID [32527728](https://pubmed.ncbi.nlm.nih.gov/32527728/) (JBC 2020, human adult muscle nAChR, complete αM4 alanine scan + aromatic table, EC50 values parsed from the HTML tables, 26 rows not already present: 25 no-net-effect, 1 GOF), PMID [19279256](https://pubmed.ncbi.nlm.nih.gov/19279256/) (Cys-loop / pre-M1 / M2–M3 coupling, gating-equilibrium table, 13 labelled rows, mostly already present), PMID [26698174](https://pubmed.ncbi.nlm.nih.gov/26698174/) (Cys-loop aspartates of the adult AChR: α D138N and β D138N LOF from the gating-equilibrium table; δ D140N and α D138E are kept as the existing LOF labels, see 4), PMID [27649498](https://pubmed.ncbi.nlm.nih.gov/27649498/) (random mutagenesis of human α1, Y233H and V275M GOF; Y233N is left out because its potency shift is only 2.0–4.4×, below the 3× rule) and two rat α7 P180 rows (P180D, P180V: desensitization half-time 4.0× and 5.8× longer, PMID 20837638). Numbering was checked residue by residue (wild-type residue at the mature position).
2. **Seven existing labels corrected, each contradicted by its own source paper** (original files untouched; `data/raw/new_literature/label_corrections.csv`). Human α1 F227A, E432A, N434A, Q435A are LOF in the curated table (PMID 29497086) but the paper says these Ala mutations "had little effect on the dose response to acetylcholine" in the wild-type receptor (EC50 ratios 0.86–1.16, not significant); the LOF label seems to come from a different (C418W) background. Human β1 F135L, β1 F137L and ε F137L are LOF in the curated table (PMID 19279256) but the paper's own table gives gating equilibrium ratios of 0.75, 1.13 and 0.75 and rate constants within 2× of wild type. All seven are relabelled No net effect in v3 only:

| variant | change | source | evidence |
|---|---|---|---|
{lcr}

3. **Five curated rows recovered from the dropped list** by a same-paper numbering vote (PMID 21610071: 34 other rows are mature-numbered, so human α7 L247S → 269, L250S → 272, V268C → 290, L270C → 292; CHRNA4 R487Q → 487 because 8 rows of the same papers are precursor-numbered). The wild-type residue matches the reference at every resolved position and neighbouring scan positions are contiguous.
4. **Still unresolved (left out on purpose):** human α1 E45R (existing LOF vs two independent gating datasets that say GOF), α1 P272V (existing GOF vs a gating ratio of 1.2), δ D140N and α1 D138E (existing LOF; gating ratio 0.75 in the same paper, but both come from a CMS study and the label may reflect surface expression), and 7 variant keys with contradictory labels inside one species (15 rows; e.g. α7 L270T, α6 N143D/M145V, α7 Q79K), which the de-duplication rule removes. A text audit of the 237 curated rows whose source paper is open access (sentences naming the mutation scanned for direction cues) flagged 24 rows; reading all 24 showed false alarms (table dumps, cysteine-accessibility experiments), so no further label was changed. Torpedo-numbered tables (e.g. PMID 38413583) are not used because the project has no Torpedo species.

The v3 table has **943 rows after de-duplication**: the 763 original rows (seven with corrected labels) plus **180 new rows** (56 human, 124 mouse; 80 LOF / 55 NNE / 45 GOF), compared with 147 new rows in Run 49. Human NNE rows rise from 83 (original) to 124, which matters because NNE is the thinnest class among human variants (human rows: 521 → 577).

**Table 1 — does adding the new rows help? (standard 5-fold CV, 10 seeds, fixed models, cells macro-F1 / micro-F1)** A: evaluate on the original rows with original-only training folds; B: same test rows, new rows added to the training folds only; C: pooled CV over all 943 rows.

| model | A: original only | B: + new rows in training | B − A (paired p) | C: pooled macro / micro | C: original rows only (macro) | C: new rows only (macro / micro) |
|---|---|---|---|---|---|---|
{chr(10).join(abc)}

**Table 2 — headline on the v3 table (943 rows) with fixed models, 20 seeds** (standard stratified 5-fold CV; 95% CI = row bootstrap of the seed-averaged out-of-fold probabilities). The "with positional encoding" rows use the in-fold encoding of Run 54 and must be read with its caveat.

| model | features | macro-F1 [95% CI] | micro-F1 = accuracy [95% CI] | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(hr)}
| always predict LOF | – | {b0[0]:.3f} | {b0[1]:.3f} | {b0[2]:.3f} | {b0[3]:.3f} | {b0[4]:.3f} | 0.000 | 0.000 |

(The pooled scores of the new rows are higher than those of the old rows because they come from systematic alanine scans of the same subunits; Table 1 column B − A is the cleaner estimate of the benefit.)
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
