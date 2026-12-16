# plus8 - cleaned training table (2026-12-16)

`final_mapped.xlsx` = plus5 (950 rows after load + dedupe) -> **859 rows**: LOF 389 / NNE 258 / GOF 212.
Built by `python -X utf8 scripts/build_final_plus8.py` (needs `plus7/label_corrections.csv`, `plus8/drop_rows.csv`, `plus8/relabel_rows.csv`); features sliced from the plus5 build with `python -X utf8 scripts/subset_features.py plus8 plus5` (`results/plus8_X.npz`, `d3_plus8.npy`, `plus8_rows.csv`).

Steps from plus5 (every step is a separate file so it can be undone):
1. **plus7**: 12 labels corrected (`plus7/label_corrections.csv`) - Haiku + blind Sonnet agreed the stored label contradicts the paper.
2. **Drop 91 rows** (`plus8/drop_rows.csv`): rows whose paper gives no defensible receptor-function label for the single variant (blind Sonnet verdict): 40 drug-pharmacology only, 18 mixed/conflicting, 11 variant not in text, 10 compound only, 8 no functional data, 4 other.
3. **Relabel 15 rows** (`plus8/relabel_rows.csv`): proposed by Sonnet, confirmed by a second Haiku pass (quotes verified in the paper text). 14 become NNE, 1 NNE->GOF.
4. 30 rows Sonnet judged "usable, label fine" and all rows confirmed by Haiku are untouched.

NOT applied: the 13 Ala-scan rows whose significant but small (1.3-1.5-fold) EC50 shifts the models read as GOF/LOF while the table says NNE (`plus7/label_corrections_threshold.csv`; `build_final_plus7.py --include-threshold`). Needs a documented NNE fold-change cutoff first.

Not checked at all: 218 rows (76 papers) with no open full text. Label error rate in the checked rows was ~1.6% clear errors, so expect a few in the unchecked rows.

Intermediate versions used by the data-cleaning ablation: `plus7r` (= plus7 + 15 relabels, rows unchanged), `plus7d` (= plus7 - 91 rows). Evidence: `datacheck/verify_haiku/` (`sonnet_review.xlsx`, `sonnet_unclear_review.xlsx`, `haiku_second_check.csv`).
