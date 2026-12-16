# plus6 - training table v6 (2026-12-14)
`final_mapped.xlsx`: plus5 + `pending_hunt_20261214e.csv` (rat alpha7 G152K GOF, rat alpha4 K158G LOF, PMID 22296725) + `pending_hunt_20261214f.csv` (99 rows from the supplementary Tables S1-S4 of PMID 35679899: human muscle AChR M4 Ala scan, 97 NNE) + frame-vote numbering rescues (`numbering_resolutions_v3.csv`); minus class F conflict `human CHRNA1 C418A` (existing LOF vs new NNE, both sides in the omitted store: `data_curation/excluded/conflicts_all.xlsx` sheet F). 1024 rows after loading (LOF 450 / NNE 340 / GOF 234).
WARNING: ~125 rows (F10, PMIDs 35679899 / 32527728) are one Ala scan, 96 % NNE: they raise the NNE share from 28 % to 33 % and are easy to predict. Always report plus6 results with and without F10 (`scripts/audit_plus6_ab.py` does both).
Build: `python scripts/assemble_new_rows_v6.py && python scripts/build_final_plus6.py && python scripts/build_plus_features.py plus6 plus5`; flags `python datacheck/verify_v3/04_flags.py plus6`.

## Result of `scripts/audit_plus6_ab.py` (final ET + both neighbour blocks, standard 5-fold CV, seeds 0-9)
| arm | n test | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p (cluster helps other rows) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| headline: train all, test all | 1024 | 0.7228 | 0.7415 | 0.7415 | 0.745 | 0.789 | 0.634 | |
| train all, test non-F10 rows | 899 | 0.6816 | 0.7127 | 0.7127 | 0.613 | 0.793 | 0.639 | 0.996 |
| train without F10, test non-F10 rows | 899 | 0.6911 | 0.7179 | 0.7179 | 0.633 | 0.790 | 0.650 | (reference) |

The Ala-scan cluster inflates the headline (NNE-F1 0.745, easy rows) but LOWERS macro-F1 on every other row by 0.0095 (p = 0.996 that it helps). Do not quote the plus6 headline; plus5 or plus4 (+ the recommended flagged-row handling) are the safer training tables.
