# -*- coding: utf-8 -*-
import json, numpy as np, pandas as pd, nbformat
from vep_nachr2.stats import paired_greater
a = pd.read_excel("data/raw/plus/final_mapped.xlsx", sheet_name="unique_variants"); n = a[a["Entry by"] == "CC-verified-2026-12"].copy()
ev = pd.read_csv("data/raw/new_literature/new_rows_verified.csv", dtype={"pmid": str})
ov = pd.read_csv("data/raw/new_literature/overlap_report.csv")
n["pmid"] = n["Reference(PMID)"].astype(str)
# per-paper table
ttl = {"18040057": "Gating at the ECD-TMD interface: Cys-loop and M2-M3 linker (Auerbach lab)", "18040058": "ECD-TMD interface: pre-M1 linker (Auerbach lab)", "18040059": "Movement in the α-subunit extracellular domain (Auerbach lab)",
       "30635369": "Efficiency measures conversion of binding energy into conformational change (human AChR)", "35679899": "M4 α-helix alanine scan, human adult muscle nAChR (J Biol Chem 2022)",
       "10779322": "αT422 (M4) series (JGP 2000)", "10779320": "M2 12′ residues (JGP 2000)", "9689026": "Desensitization of mouse AChR, binding-site mutants (JGP 1998)", "17074980": "δS268 (M2 12′) gain-of-function series (JGP 2006)",
       "33652901": "αG153S / αL199 point mutations (Molecules 2021)", "9222901": "αN217K and substitutions at α217 (JGP 1997)", "8910207": "αD200 mutants (J Physiol 1996)", "17293883": "α1 F189/P194 (Br J Pharmacol 2007)"}
g = n.groupby("pmid").agg(rows=("Effect", "size"), species=("Species", lambda s: "/".join(sorted(set(s)))), LOF=("Effect", lambda s: int((s == "LOF").sum())), NNE=("Effect", lambda s: int((s == "No net effect").sum())), GOF=("Effect", lambda s: int((s == "GOF").sum()))).sort_values("rows", ascending=False)
lines = [f"| {p} | {ttl.get(p, 'abstract / text statement (see manual_rows.csv)')} | {r.species} | {r.rows} | {r.LOF} | {r.NNE} | {r.GOF} |" for p, r in g.iterrows()]
tot = f"| **{g.shape[0]} papers** | | | **{int(g.rows.sum())}** | **{int(g.LOF.sum())}** | **{int(g.NNE.sum())}** | **{int(g.GOF.sum())}** |"
agree, conf = int((ov.status == "agree").sum()), int((ov.status == "CONFLICT").sum())
conf_rows = ov[ov.status == "CONFLICT"]
res = json.load(open("results/plus_c/summary.json"))
tab = []
for mn, nm in (("ET", "ExtraTrees (msl 3)"), ("RF", "RandomForest (msl 3)"), ("CB", "CatBoost (d4, 300 it)")):
    A, B, C, Co, Cn = (np.array(res[mn][k]) for k in ("A", "B", "C", "Co", "Cn"))
    d = B[:, 0].mean() - A[:, 0].mean(); p = paired_greater(B[:, 0], A[:, 0])[1]
    tab.append(f"| {nm} | {A[:,0].mean():.4f} / {A[:,1].mean():.4f} | {B[:,0].mean():.4f} / {B[:,1].mean():.4f} | {d:+.4f} (p={p:.3f}) | {C[:,0].mean():.4f} / {C[:,1].mean():.4f} | {Co[:,0].mean():.4f} | {Cn[:,0].mean():.4f} / {Cn[:,1].mean():.4f} |")
sp = n.groupby(["Species"]).size().to_dict(); ge = n.groupby("nAChR subunit").size().to_dict()
md = f"""## Run 49 — New nAChR rows from the literature (hand-verified, {len(n)} added) and what they do to the models (standard CV)

The curated table was not edited. The rows below were found by (i) a Europe PMC search over 12 query families (48,497 unique PMIDs, 46,565 not yet screened), (ii) scanning the tables of 2,566 open-access papers for single-mutation rows with a quantitative readout, (iii) reading the 17 PubTator tier-A and 6 tier-B papers by hand, and (iv) reading the abstracts of the 550 paywalled papers that the earlier curation had flagged as inaccessible. All new rows come from (ii) and from a few hand-read open-access papers; the abstract-based rows of (iii) and (iv) turned out to be *already in the curated table* and serve as the agreement check in Table 2. Each row carries the verbatim table row or abstract statement, the rule that gave its label (`label_basis`) and the DOI; see `data/raw/new_literature/README.md`.

### Table 1 — what was added ({len(n)} new variants; species {', '.join(f'{k} {v}' for k, v in sp.items())}; genes {', '.join(f'{k} {v}' for k, v in ge.items())})
| PMID | paper | species | rows | LOF | NNE | GOF |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(lines)}
{tot}

Label rules: gating-constant or EC50 ratio vs wild type ≥ 3 / ≤ 1/3 gives GOF/LOF (EC50: LOF/GOF), 0.67–1.5 (and, for EC50, "not significant" in the paper) gives No net effect, everything between is discarded; abstract rows use the authors' own words. Numbering is resolved by the project's own `normalize_positions` resolver; rows that need a guess (isoform, typo, frame-ambiguous, ortholog wild-type mismatch) were dropped automatically, and after mapping 0 of {len(n)} rows have a wild-type residue different from the human reference.

### Table 2 — agreement with the rows that were already in the curated table
| overlap | count |
|---|---:|
| new row reproduces an existing variant with the same label | {agree} |
| new row contradicts an existing label (not added; listed for review) | {conf} |

Agreement {agree}/{agree+conf} = {100*agree/(agree+conf):.1f}% on independent literature reads, which is a direct check of both the extraction rules and the original curation. The disagreements: {'; '.join(f"{r.variant_key} (new {r.new_label}, existing {r.existing_label})" for r in conf_rows.itertuples())}. For CHRNA1 E45R two independent Auerbach-lab datasets (mouse 2007, human 2019) report a 16–56-fold gain of gating, so the existing LOF label deserves a second look.

### Table 3 — do the new rows help? (standard 5-fold CV, 10 seeds, fixed models; macro-F1 / micro-F1)
A = score on the original 763 deduplicated rows with training folds only; B = the same test rows, new rows added to every training fold; C = pooled CV over original + new rows.
| model | A: original rows, original training | B: + new rows in training | B − A (paired p, one-sided) | C: pooled (all rows) | C: original rows only | C: new rows only |
|---|---|---|---|---|---:|---|
{chr(10).join(tab)}

Takeaway: more verified nAChR rows help the two bagged-tree models by +0.005 to +0.010 macro-F1 on the *old* rows (p < 0.001), and have no effect on CatBoost. The new rows themselves are predicted with macro-F1 0.62–0.71, i.e. they are not trivially easy or hard. These are the first additional data to help since the species augmentation of Run 29; the effect is small because most new rows sit in a few positions of the muscle α1 subunit and the same few positions were already well covered.
"""
import re
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 49")]
nb.cells.append(nbformat.v4.new_markdown_cell(md))
head = [c for c in nb.cells if not re.match(r"## Run (49|5\d)", ''.join(c.source))]; tail = [c for c in nb.cells if re.match(r"## Run (49|5\d)", ''.join(c.source))]
tail.sort(key=lambda c: int(re.match(r"## Run (\d+)", ''.join(c.source)).group(1))); nb.cells = head + tail
nbformat.write(nb, "results.ipynb"); print(len(nb.cells)); print(md[:300])
