# What every kept-aside / omitted file is, and how to win rows back from it

Written 2026-12-14. Row counts were measured on the files, not copied from older READMEs.
Pipeline reminder: 3 hand-curated workbooks -> `clean.py` -> 874 de-duplicated rows -> routed into buckets -> training table (v1 763 -> v3 943 -> **v4 = `plus4`**).

## A. Source workbooks (the only files you should edit by hand)
| file | rows | what it is |
|---|---|---|
| `raw/human_batch1.xlsx` | 413 | your first human curation (was `nachr_db_manual.xlsx`) |
| `raw/human_batch2.xlsx` | 521 | second human batch (was `human_manual2.xlsx`) |
| `raw/mouse.xlsx` | 309 | mouse/rat curation (was `mouse_data_manual.xlsx`) |
| `raw/combined_raw_deduplicated.xlsx` | 874 | generated; union of the three after de-duplication |

## B. The routing buckets of `clean.py` (874 = 763 + 17 + 60 + 3 + 31)
| file | rows | why it was set aside | how to get rows back |
|---|---|---|---|
| `cleaned/single_substitutions.xlsx` | 763 | **kept** - single missense, clear label. 55 of them later died in the numbering QA of `normalize_positions.py` | see numbering below |
| `excluded/ambiguous_effect.xlsx` | 17 | label is the literal string `LOF/GOF` (paper reports both, e.g. EC50 up but desensitisation slower). 9 of the 17 carry PMID **8346083, which is a paediatric-trauma paper** (wrong PMID; they are alpha7 E237A / L254x / L255x channel-domain mutants) | find the right source paper for 8346083, then decide one direction per variant from the paper's headline measurement. Realistic yield: 9-15 rows |
| `excluded/effect_conflict.xlsx` | 60 (30 variants) | same species+gene+position+AA reported with two different labels | **now also in `conflicts_all.xlsx`**; adjudicate by reading both papers (see D). Yield: ~15-20 rows when the conflict is just two assays |
| `excluded/multi_mutation.xlsx` | 3 | double/triple mutants | unusable for a single-substitution model |
| `excluded/other_non_substitution.xlsx` | 31 | 15 deletions, 10 stops, 4 frameshifts, 1 insertion, 1 substitution that failed parsing | not missense; only useful as "truncation = LOF" anchors in a separate analysis. The 1 substitution row can be fixed by hand |
| `contradictions/effect_conflicts_review.xlsx` | 30 variants | side-by-side view of the 30 conflicts with titles, techniques, clickable DOIs | the sheet to adjudicate from |

## C. Numbering rescue
| file | rows | content | how to get rows back |
|---|---|---|---|
| `excluded/numbering_unresolved.xlsx` | 73 (66 substitutions) | why: 29 frame_ambiguous (wild-type residue matches BOTH precursor and mature numbering), 27 ambiguous, 9 no_match, 1 no_reference | open the paper, find which numbering it uses, add a line to `VEP Nachr2/data/raw/numbering_resolutions.csv` (columns: gene, species, reported_position, initial_aa, new_aa, resolved_position, resolved_initial_aa, basis, confidence). 54 distinct PMIDs, 33 of them have PMC full text. 34 rows were already fixed this way (`numbering_resolutions_review.xlsx` sheet `resolved_applied`), 5 more by a same-paper frame vote in Dec 2026. ~40 rows still open |
| `excluded/frame_ambiguous_suggestions.csv`, `to_resolve_manifest.csv`, `resolution_candidates.json`, `pdf_match_results.json`, `contexts.json` | - | working files of that rescue (paper contexts around each variant) | read-only helpers |
| `excluded/paywalled papers*`, `paywalled_pmids.txt`, `download_these_pmids.txt` | - | PDFs you downloaded by hand / the PMIDs still to download | drop new PDFs here and re-run `match_pdfs.py` |

## D. Conflicts (the "omitted" store)  -  NEW 2026-12-14
`excluded/conflicts_all.xlsx` + `excluded/conflict_row_keys.csv` (built by `build_omitted_conflicts.py`):
| class | rows | meaning | in plus4? |
|---|---|---|---|
| A_source_conflict | 30 | the 30 variants of `effect_conflict.xlsx`. The merge step that built `merging_data/final.xlsx` had silently collapsed each pair into ONE row with an arbitrary label - **all 30 were still in the v3 training table** | removed |
| B_new_vs_existing | 4 | E45R, P272V (alpha1), delta D140N, alpha1 D138E: December literature evidence contradicts the curated label and was never resolved | removed |
| D_dedupe_dropped | 15 | within-species duplicates with different labels; `loader.dedupe_variants()` dropped them at load, now they are physically out | removed |
| C_cross_species | 18 (9 variants) | same residue and mutant AA, different species, different label (e.g. alpha4 S280F: human GOF, mouse GOF, rat LOF) | kept (different experiments); `build_final_plus4.py --drop-cross-species` removes them |

## E. Scraper output (LLM-extracted, never reviewed)
| file | rows | status |
|---|---|---|
| `datascraper/a try/extracted_mutations.xlsx` | 143 | Gemini extraction, all `Pending`, species column empty (assumed mouse). 86 of 143 are already in the training table, 57 are not. Many come from papers about toxins on human/rat chimeras, so species/numbering are unreliable |
| `datascraper/human_automation/extracted_human_mutations.xlsx` (+ `.prekill/.postkill/.safebak`) | 170 | qwen2.5 extraction, `Pending`. 82 already in the table, 88 not |
| `datascraper/medgemma_trial/*` | - | 50-paper extraction benchmark: medgemma vs qwen output + a hand gold set |
How to use: they are a **candidate list, not data**. Each row needs the blind check of `datacheck/verify_v3/` (finds the variant in the paper, returns what the paper says, verbatim quote) and a human glance. Expect roughly half to survive.

## F. Papers you could not read
| file | rows | content |
|---|---|---|
| `paper_filter/inaccessible_human.xlsx` | 367 papers (82 already in the table) | no PMC / Unpaywall full text. 112 abstracts contain a point-mutation token, 27 contain >= 3 |
| `paper_filter/inaccessible_mouse.xlsx` | 183 papers (30 already in the table) | same; 41 abstracts contain a token, 4 contain >= 3 |
| `datascraper_results/papers_seen.csv/.xlsx` | 2154 papers | everything any scraper has seen (`have_data`, `do_not_fetch`) |
Route: download the PDFs of the ~110 abstracts with tokens (library / interlibrary loan), put them in `excluded/paywalled papers2/`, then extract with `data_hunt/extract_rows.py` logic. Highest value first: sort `inaccessible_human.xlsx` by number of tokens in the abstract.
**Every paper ever looked at is now in one place: `data_hunt/papers_ledger.csv` (pmid, pmcid, doi, status). Rebuild with `python data_hunt/build_ledger.py`.**

## G. Training-table lineage (all in `VEP Nachr2/data/raw/`)
| file | rows | note |
|---|---|---|
| `final.xlsx`, `final_mapped.xlsx` | 893 | v1/v2 (original curation; `merging_data/final.xlsx` is its unmapped parent) |
| `plus/`, `plus2/` | 910 | + 147 hand-verified rows |
| `plus3/` | 1068 raw -> 943 after load/dedupe | + 7 label corrections + 180 rows |
| `plus4/` | built by `scripts/build_final_plus4.py` | v3 minus the 49 conflict rows (+ new hunt rows) |
| `cysloop_aug*.csv`, `homolog_ledger.csv` | 51 | GABRB3 / GlyR homolog rows, training-only |
| `new_literature/exclusions.csv` | 9 | new rows held back (ortholog wt mismatch, unclear per-subunit numbering, borderline 2.9x shift) |
| `new_literature/overlap_report*.csv` | 69 | new rows that duplicate an existing variant: 60 agree, 9 conflict |
| `splice_audit.csv`, `numbering_resolutions.csv`, `label_corrections.csv` | - | audits / manual overrides |

## Addendum 2026-12-14 (2nd session)
| file | what it is | how to get more rows from it |
|---|---|---|
| `data_curation/excluded/conflicts_all.xlsx` sheet `F_new_vs_existing_plus6` + `conflict_row_keys_plus6.csv`, `conflict_new_side_plus6.csv` | class F: hunt rows that contradict an existing row (human alpha1 C418A: existing LOF vs new NNE, 1.39-fold) - both sides left out of plus6 | read the two papers' tables; decide by the >=3-fold / 0.67-1.5-fold rule (NNE), then delete the key from `conflict_row_keys_plus6.csv` and add the row to `pending_hunt_*.csv` |
| `datacheck/output/harsh_label_review.xlsx` | 14 rows where the 27B model still disagreed with the table, with my hand verdict (4 are model errors, 6 are table problems [4 label + 2 row-class F3/F9], 4 unresolved) | resolve the 4 unresolved from the papers' figures; drop/relabel `29497086 F414A`, `C222A`, `15504901 T150A`, `24804708 G296S` |
| `datacheck/output/plus5_row_flags.xlsx`, `plus6_row_flags.xlsx` | per-row flags incl. F9 engineered background, F10 bulk Ala-scan cluster | each flag class is a candidate set to drop or re-curate |
| `data_hunt/supp/` , `supp_index.csv`, `supp_scan.csv` | supplementary files of OA papers (Europe PMC endpoint) | `python data_hunt/scan_supp.py`, open the top files in `supp_scan.csv`; first success = PMID 35679899 Tables S1-S4 |
| `VEP Nachr2/data/raw/new_literature/pending_hunt_20261214{b..f}.csv` | rows found by the hunt, in the same schema as `candidates_*.csv` | rename to `candidates_hunt_*.csv` to include in the next build (v5/v6 builders already glob `pending_hunt_*.csv`) |
