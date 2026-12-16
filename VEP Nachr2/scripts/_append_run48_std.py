# -*- coding: utf-8 -*-
import nbformat
md = """## Run 48 — GABRB3 (Absalom 2022) double-checked, structure-based homolog mapping, and homolog augmentation (standard CV)

Goal: add the 53 functionally characterised GABRB3 missense variants (Absalom et al. 2022, PMID 35383156) and a few GlyR / GABA-A variants as extra **training-only** rows. They are *not* nAChR variants, so they are never test rows; the 763 nAChR rows are the only rows that are ever scored. Every protocol below is standard (random-fold) stratified 5-fold CV, 10 seeds.

### Table 1 — verification of the Absalom data (four independent checks)
| check | result |
|---|---|
| wild-type residue of every variant vs UniProt P28472 (GABRB3, 473 aa) | 53 / 53 match, no numbering offset |
| counts vs the paper's own text ("54 variants studied: 20 GOF, 24 LOF, remaining 10 no change"; one of the 54 is an insertion) | 20 GOF / 23 LOF + 1 insertion / 10 neutral: identical |
| a pair stated in the text (T281A = GOF, T281I = LOF) | identical in the table |
| labels re-derived from the paper's own EC50 source data (Source Data file, Fig. 3, Welch t-test vs wild type, p < 0.001; 51 of the 53 variants have data there) | 50 / 51 agree: all 20 GOF, all 22 LOF, 8 of 9 neutral; the one disagreement is V37G (small shift, ΔlogEC50 = +0.16, p = 0.0009; the authors call it neutral after multiple-comparison correction) |

### Table 2 — structure-based alignment GABRB3 → CHRNA7 (TM-align-style: seed with BLOSUM62, superimpose Cα, re-align on a distance score, iterate)
| template pair | aligned residues | TM-score | median Cα distance | within 4 Å | sequence identity |
|---|---:|---:|---:|---:|---:|
| GABRB3 (4COF chain A) → α7 (7EKT chain A) | 324 | 0.759 | 1.32 Å | 94% | 20.7% |
| GABRB3 (AlphaFold P28472) → α7 | 346 | 0.775 | — | 87% | 19.7% |
| GlyR α1 (AlphaFold P23415) → α7 | 356 | 0.788 | — | 86% | 18.8% |
| GlyR β (AlphaFold P48167) → α7 | 346 | 0.792 | — | 89% | 19.9% |
| GlyR α2 (AlphaFold P23416) → α7 | 365 | 0.792 | — | 84% | 18.6% |
| GABRA1 (AlphaFold P14867) → α7 | 338 | 0.762 | — | 90% | 17.5% |

Sanity checks on the mapping: the two Cys-loop cysteines C161 / C175 of GABRB3 map to α7 C150 / C164; the pore residue L284 of GABRB3 (the 9′ leucine whose mutants L284R/M/P are GOF) maps exactly onto α7 L270 (the 9′ leucine, mature L248, the classic L248T GOF site); T281 → T267. Crystal-based and AlphaFold-based GABRB3 maps agree on 96.0% of residues exactly (97.8% within ±1); the structure-based maps agree with the independent Ensembl-Compara sequence alignments of the nAChR paralogues on 90–96% of residues (97–99% within ±2). The earlier BLOSUM-only global alignment (≈ 22% identity) was replaced by this one.

### Table 3 — rows that were built (data/raw/cysloop_aug_v3.csv)
| source | rows | LOF | NNE | GOF | wild-type identical in α7 | wt-compatible (BLOSUM ≥ 0, Cα < 2.5 Å) | weak |
|---|---:|---:|---:|---:|---:|---:|---:|
| GABRB3, Absalom 2022 | 45 | 22 | 4 | 19 | 15 | 12 | 18 |
| GlyR α1 Q177K, β M177R / W310C, α2 N38K / K213E / T269M | 6 | 4 | 0 | 2 | 0 | 4 | 2 |
Excluded after reading (ledger `data/raw/homolog_ledger.csv`): GLRB L285R (leak current and reduced peak current: mixed), GLRA2 V-22L (signal peptide), GABRA1 A332V (authors: "molecular change of function"), GABRG2 M199V (no functional assay).

### Table 4 — do the training-only homolog rows help? (standard CV, 10 seeds, fixed models, macro / micro-F1)
| model | training rows | macro-F1 | micro-F1 | Δ macro vs baseline (paired p, one-sided) |
|---|---|---:|---:|---:|
| ExtraTrees (msl 3) | baseline | 0.6483 | 0.6729 | — |
| ExtraTrees | + identical-wt / core rows (31) | 0.6417 | 0.6655 | -0.0066 (p=0.997) |
| ExtraTrees | + all mapped rows (51) | 0.6434 | 0.6670 | -0.0048 (p=0.995) |
| RandomForest (msl 3) | baseline | 0.6292 | 0.6636 | — |
| RandomForest | + identical-wt / core rows (31) | 0.6293 | 0.6626 | +0.0001 (p=0.48) |
| RandomForest | + all mapped rows (51) | 0.6307 | 0.6642 | +0.0015 (p=0.28) |
| CatBoost (d4, 300 it) | baseline | 0.6260 | 0.6477 | — |
| CatBoost | + identical-wt / core rows (31) | 0.6275 | 0.6477 | +0.0014 (p=0.31) |
| CatBoost | + all mapped rows (51) | 0.6194 | 0.6405 | -0.0066 (p=0.998) |

Takeaway: the verified, structure-aligned homolog rows do not help any model (−0.007 to +0.002, none significant in the helpful direction). A different family's variant is, at best, noise for a model that already knows each nAChR gene; the label-quality of the rows is not the issue (Table 1), the transfer is. The rows are kept in the repository as training-only data (`data/raw/cysloop_aug_v3.csv`) but are **not** added to the nAChR evaluation set.
"""
nb = nbformat.read("results.ipynb", as_version=4); nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
