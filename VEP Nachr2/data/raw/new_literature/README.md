# New literature rows (December 2026) — provenance and rules

Nothing in `data/raw/final.xlsx`, `final_mapped.xlsx` or the three curated source workbooks was edited. The new rows live here and are merged into a **separate** table:

```
data/raw/final.xlsx (unique_variants)   +   data/raw/new_literature/new_rows_verified.csv
        --scripts/build_final_plus.py-->   data/raw/plus/final.xlsx
        --scripts/normalize_positions.py (same resolver as the original data)-->   data/raw/plus/final_mapped.xlsx
```
Load with `load_mutation_data(data_file="plus/final_mapped.xlsx")`. New rows carry `entry_by = CC-verified-2026-12`.

## Files
| file | content |
|---|---|
| `candidates_gating.csv` | single mutants from Auerbach-lab Europe PMC/PMC tables with a reported gating-equilibrium fold change (mutant / wild type) |
| `candidates_ec50.csv` | EC50-ratio rows from the human adult muscle nAChR M4 alanine scan (PMID 35679899) |
| `manual_rows.csv` | rows read by hand from abstracts/tables (evidence quoted verbatim in the `evidence` column) |
| `exclusions.csv` | rows kept for the record but excluded (ortholog wild-type mismatch, unclear per-subunit numbering) |
| `numbering_overrides.csv` | rows whose reported (mature) position also matched the precursor frame; the frame was made explicit (+20 for mouse α1) |
| `new_rows_verified.csv` | the assembled table (`include` = used) |
| `doi_cache.json` | PMID → DOI cache |

## Label rules (recorded per row in `label_basis`)
* Gating equilibrium constant (Keq, θ, E2) mutant/wild type: ≥ 3 → GOF; ≤ 1/3 → LOF; 0.67–1.5 → No net effect; the grey zones (1/3–0.67 and 1.5–3) are **dropped**.
* EC50 mutant/wild type: ≥ 3 → LOF; ≤ 1/3 → GOF; "no current" → LOF; No net effect only when 0.67–1.5 **and** the paper does not flag the shift as significant. The paper's own "fold change" columns are not used (their direction convention differs between tables).
* Slow-channel / fast-channel syndrome mutations, or sentences where the authors state the direction (e.g. "markedly increases sensitivity to ACh"): label as stated, quoted in `evidence`.

## Quality checks applied to every row
1. wild-type residue must match the species reference at the resolved position (the original `normalize_positions` resolver); rows that need a guess (`isoform`, `typo`, `frame_ambiguous`, `*_wt_mismatch`) are dropped automatically (`DROPPED by numbering QA`).
2. after mapping to the human numbering the wild-type residue must equal the human reference residue (0 mismatches among the 147 rows).
3. rows duplicating an existing variant are not added: same label → counted as corroboration, different label → reported as CONFLICT and not added (3 conflicts, below).
4. Labels were cross-checked against the 52 variants that were already in the curated table: 49 agree (94%), 3 conflict (listed in `overlap_report.csv`).

Known conflicts with the existing curated table (left untouched, flagged for review; 3 in total):
* CHRNA1 (human) P272V: existing GOF; Sine-lab Θ2 table (PMID 18663134) gives 1.2× wild type (No net effect).
* CHRNA1 (human) E45R: existing LOF (PMID 16281039); two Auerbach-lab datasets report a 16–56-fold *increase* in gating (mouse 2007, PMID 18040058; human 2019, PMID 30635369).
* CHRNA1 (human) F227A: existing LOF (PMID 29497086); PMID 35679899 reports EC50 6.51 vs 7.61 µM for wild type (0.86×, not significant).

## Homolog (non-nAChR) training-only rows
`../cysloop_aug_v3.csv` (51 rows: GABRB3 from Absalom 2022 + 6 GlyR rows) are mapped onto CHRNA7 with a structure-based alignment; they are never test rows (see results.ipynb Run 48 for the verification).

## Update 2026-12-12 (night 2): table v3 = `../plus3/final_mapped.xlsx`
Built with `python scripts/build_final_plus.py plus3` (the earlier `../plus/` table is kept unchanged so Runs 49-52 stay reproducible).

* New sources parsed from PMC **HTML** (NCBI efetch returned no article body for these; 94 such papers were re-fetched with `scripts/rescue_nobody_pmc.py`): PMID 32527728 (human α1 M4 Ala scan, `candidates_jbc2020.csv`), PMID 19279256 (Sine-lab Θ2 table, `candidates_theta_html.csv`), PMID 27649498 and PMID 26698174 and the α7 P180D/V rows (`manual_rows.csv`).
* **Label corrections** (`label_corrections.csv`, applied only in v3): 7 existing labels that contradict their own source paper (human α1 F227A, E432A, N434A, Q435A from PMID 29497086; human β1 F135L, F137L and ε F137L from PMID 19279256) were changed from LOF to No net effect; the source sentence / table values are quoted per row.
* **Numbering recoveries** (`numbering_resolutions_v2.csv`): five rows that were dropped for an undecidable numbering frame, resolved by a same-paper frame vote (PMID 21610071: α7 L247S, L250S, V268C, L270C; CHRNA4 R487Q).
* Still conflicting and **not** changed (need a human decision): α1 E45R, P272V; δ D140N and α1 D138E (existing LOF from PMID 26698174; the abstract says δD140N attenuates surface expression and apparent gating, so the LOF label is kept and my Θ2-based NNE rows for them are in `exclusions.csv`).
* Excluded on purpose: Torpedo-numbered tables (PMID 38413583, no Torpedo species in the project), α1 Y233N (shift 2.0-4.4×), double/triple mutants, 'no expression' cases other than 'no current'.
