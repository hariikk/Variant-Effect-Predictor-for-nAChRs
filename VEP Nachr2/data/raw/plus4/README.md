# plus4 - training table v4 (2026-12-14)
`final_mapped.xlsx` (sheet `unique_variants`, 1025 raw rows -> 930 after `load_mutation_data` + `dedupe_variants`): v3 minus 49 conflict rows (`data_curation/excluded/conflicts_all.xlsx`, classes A/B/D), PMID clean-up, + hunt rows (`data/raw/new_literature/candidates_hunt_20261214.csv`).
Load: `load_mutation_data(data_file="plus4/final_mapped.xlsx")`; features `results/plus4_X.npz` (82 cols), 3-D distances `results/d3_plus4.npy`, row list `results/plus4_rows.csv` (check it matches before use). Row flags: `datacheck/output/plus4_row_flags.xlsx` / `plus4_flag_by_row.csv`.
Rebuild: `python scripts/assemble_new_rows_v4.py && python scripts/build_final_plus4.py [--drop-cross-species]` then `python scripts/build_plus_features.py plus4 plus3`.
`final.xlsx` here is the unmapped parent. v3 (`../plus3/`) is untouched.
