# data_hunt - finding more labelled nAChR variants without re-reading old papers

Started 2026-12-14. **Rule: every paper that is looked at is logged, so no paper is ever read twice.**

## The ledger (check this FIRST)
* `papers_ledger.csv` - one row per paper ever seen by any session (PMID, PMCID, DOI, title, status, sources). ~11.5 k papers. Rebuild: `python data_hunt/build_ledger.py` (merges the training table, the cached PMC full texts, the old scraper worklists `data_curation/datascraper_results/papers_seen.csv`, and `hunt_log.csv`).
* status values: `in_training_table` - already contributes rows | `rows_added` - rows added in a hunt | `reviewed_*` - read by hand, outcome in `notes` | `scanned_fulltext_no_usable_rows` - full text scanned, nothing usable | `screened_abstract_only` - title/abstract screened, no PMC text | `screened_abstract_fulltext_not_nAChR_mutational` | `scanned_oa_xml` - older OA scan | `worklist_seen` - scraper candidate never reviewed | `inaccessible_paywalled`.
* `hunt_log.csv` - the per-hunt log (append with `update_hunt_log.py`; add the next hunt as a new function/date).

## Pipeline (all scripts are resumable; run with `python -I -X utf8`)
| step | script | output |
|---|---|---|
| 1 discover | `discover_pubmed.py` (title/abstract PubMed queries for nicotinic receptor + mutation terms, minus the ledger) | `candidates_pubmed.csv` (5418 unseen PMIDs, 2207 with PMC id) |
| 1b discover (labs/authors) | `discover_labs.py` (62 mutagenesis labs) - 0 unseen: all already in the candidates | - |
| 2 fetch | `fetch_candidates_batch.py` (PMC efetch XML, 20 per call), `fetch_html.py` (PMC website HTML for the 1021 papers whose XML has no body; 30 % of those pages hold the full text, the rest are scanned PDFs) | `VEP Nachr2/data/raw/literature/{xml,html}` |
| 3 scan | `scan_candidates.py`: finds point-mutation tokens in functional context and validates each token against the reference sequences (human/mouse/rat, precursor or mature) of the subunits the paper is about | `scan_results.csv` (608 nAChR papers; 61 with >= 3 validated tokens) |
| 3b gap analysis | `gap_analysis.py`: for papers ALREADY in the table, lists validated variants that are not rows | `gap_results.csv` - the best remaining source: 36 papers with >= 3 untabulated variants |
| 4 extract | `extract_rows.py PMCxxxx` (local Ollama qwen2.5:7b proposes label + verbatim quote; the quote is checked against the text) and `abstract_digest.py` (compact abstract digest for hand review) | `extracted/*.csv` - candidates only, **never** straight into the table |
| 5 curate | `hunt_rows_20261214.py` - hand-checked rows with quoted evidence | `VEP Nachr2/data/raw/new_literature/candidates_hunt_20261214.csv` |
| 6 build | `cd "VEP Nachr2"; python scripts/assemble_new_rows_v4.py; python scripts/build_final_plus4.py` | `data/raw/plus4/final_mapped.xlsx` |
| 7 features | `python scripts/build_plus_features.py plus4` | `results/plus4_X.npz`, `results/d3_plus4.npy` |
| 8 log | `update_hunt_log.py`, `build_ledger.py` | ledger |
Other sources tried: `uniprot_pull.py` (UniProt Mutagenesis / Natural-variant features: only 146 features, 66 not in the table, mostly dbSNP polymorphisms without function) - not worth repeating.

## Label rules (same as `new_literature/README.md`)
fold change of a gating constant / EC50 / burst or open time vs wild type: >= 3x GOF or LOF (EC50 up = LOF), 0.67-1.5 = no net effect, grey zone dropped; "no current / did not express" = LOF; author-stated slow-/fast-channel class accepted. Ligand-pharmacology results (toxin, PAM, antagonist selectivity) and multi-mutation constructs are NOT used. Numbering: give the paper's own numbering; `normalize_positions.py` anchors it on the wild-type residue; when the wild type matches in two frames, add a same-paper frame vote to `new_literature/numbering_resolutions_v3.csv` or `numbering_overrides.csv` (example: alpha4 T261 of PMID 38583864 is legacy numbering = precursor T293).

## What the 2026-12-14 hunt found (honest summary)
* The open-access pool is nearly exhausted: of 5418 unseen candidates, 2207 have PMC text; only 608 pass the nAChR + mutation filter and only 61 of those hold >= 3 validated variants. Most real mutational studies were already in the table.
* The richest remaining source is the gap analysis (variants described in papers that are already in the table), not new papers.
* Added: alpha4 T261L/I/V/A, rat alpha9 E72Q/E202Q, alpha10 E71Q/E201Q/E287Q, rat alpha7 D42A/D44A/K46A/L119D, human alpha7 F187S, alpha1 Y233N, F227V/Y/W/K/E/L (+ rows recovered by numbering votes). 10 CMS mutants of the 2026 Nature paper (PMID 42386970) all agreed with the table (independent corroboration).
* Not worth more effort: the 144 pending scraper rows (87 have no reference wild-type match at the reported position), the 3.2 k abstract-only candidates (explicit single-variant statements are rare), UniProt.

## Update 2026-12-14 (2nd session)
* **Chunker bug fixed** (`datacheck/verify_v3/vlib.py`): PMC XML tables kept in `<floats-group>` outside `<body>` were silently skipped (803 of ~5091 cached XMLs). Rescan: `scan_results.csv` 69 papers with >= 3 validated tokens (was 61); `gap_results.csv` re-run (backups `*_before_tablefix.csv`).
* **Supplementary files**: Europe PMC `https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/supplementaryFiles` returns a zip for OA articles (the PMC website itself is behind a CAPTCHA - not used). `fetch_supp.py` -> `supp/<PMCID>/`, `supp_index.csv`; `scan_supp.py` -> `supp_scan.csv`. Only ~20 % of papers have supplementary files. First hit: PMID 35679899 Tables S1-S4 (human muscle AChR M4 Ala scan, 152 EC50 rows; parsed with a pEC50 consistency check, 8/8 spot checks vs the main text) -> `pending_hunt_20261214f.csv`.
* Dead ends: Europe PMC preprints; Semantic Scholar open-access PDF links (`oa_nonpmc.py`: 1 usable PDF in 241 tries); abstract-only pool needs institutional access.
* Reviewed this session (all logged in `hunt_log.csv`): 32527728, 35679899, 43104092, 22296725 (rows), 20650284 (audit flag F9), 38132895, 24804708, 21683344, 24144909, 24682045, 26952864, 19066450, 32235384, 33030681, 25080583, 15731194, 18040057/8/9.
* Pending inputs: `VEP Nachr2/data/raw/new_literature/pending_hunt_20261214{b,c,d,e,f}.csv` (b-d are in plus5, e-f in plus6).


## Overnight hunt 2026-12-16 (Ollama qwen2.5:7b, num_ctx 4096, ~5 GB)
* Truth check first: tables `plus3..plus8` exist (plus8 = 952 rows); `review_queue.py` flags a candidate as known if it is in ANY plus*/final_mapped.xlsx or any new_literature candidates/pending/new_rows_verified file.
* New discovery: `discover_pubmed2.py` (broader synonyms; 3789 unseen, 2211 nAChR-related, 708 with PMC -> fetched, 123 scanned, 8 with >=3 validated tokens) -> `candidates_pubmed2.csv`, `scan_results2.csv`.
  `discover_citations.py` (elink cited-in + related from every paper that already gave rows; 3649 nAChR candidates, 1648 PMC -> 634 scanned, 24 with >=3) -> `candidates_citations.csv`, `scan_results3.csv`. Most hits are reviews / cryo-EM / insect papers.
* Ollama miners (all candidates only, quote verified against the text, labels from a 7B model are NOISY: gene often wrong, binding/expression read as LOF, multi-mutants): `abstract_llm.py` -> `staging/abstract_llm{,2,3}.csv`; `extract_rows.py` on gap papers / scan hits -> `extracted/`; `review_queue.py` merges them -> `staging/review_queue.csv` (hand review required).
* No deep-mutational-scanning dataset for nAChR exists (web search); A7DB (2005) is a dead database paper.
