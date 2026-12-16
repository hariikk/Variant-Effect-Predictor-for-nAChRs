# Audit of the nAChR GOF/LOF/NNE project - 2026-12-14

Scope: v3 training table (`VEP Nachr2/data/raw/plus3/final_mapped.xlsx`; 1068 raw rows -> 979 substitutions -> **943** after the loader's de-duplication), the headline pipeline (82 base features + sequence block + 3-D block, ExtraTrees leaf 2, standard 5-fold CV), and the data kept aside. Paper-grouped CV was out of scope, as asked.
Nothing was committed and no existing file was modified; everything new sits next to the old files.

## 1. Data: what should not be in the training table
| # | finding | rows | evidence / file |
|---|---|---|---|
| D1 | **30 conflicting variants are in the table as ONE row with an arbitrary label.** The Nov-2026 merge (`merging_data/final.xlsx`) collapsed each conflicting pair into a single row. Example: CHRNA7 Y188F is LOF in the table, LOF vs NNE in the sources | 30 | `data_curation/excluded/conflicts_all.xlsx` class A |
| D2 | 4 more unresolved new-vs-existing conflicts (alpha1 E45R, P272V; delta D140N; alpha1 D138E) | 4 | class B |
| D3 | 15 within-species duplicate rows with different labels (dropped at load by `dedupe_variants`, still in the xlsx) | 15 | class D |
| D4 | **9 PMIDs are other papers** (e.g. 26340455 = rat platelet aggregation, 8346083 = paediatric trauma, 33740418 = AML, 17158315 = origin of life). 4 rows have *only* wrong PMIDs (CHRNA7 E93A, R228C, V251T, P491A - no valid source at all), 24 more have one wrong PMID next to a right one. 26340455 is a one-digit typo of 26340537 | 28 | `datacheck/output/v3_row_flags.xlsx` sheet `bogus_pmids` |
| D5 | **150 rows (16 %) are ligand-pharmacology rows**: the label is the change in a conotoxin / PAM / antagonist / toxin effect, not receptor function. They are inconsistent even inside one paper (PMID 22774872: toxin IC50 up = GOF; PMID 37239959: toxin IC50 up 3.4x = "no net effect") | 150 | flag F3 |
| D6 | PMID 25957813 (rat alpha4 phosphosite S/T->A/D scan): the 4 GOF labels are "hypersensitive to NICOTINE" while the same mutants have higher ACh EC50 (Y576A 55 vs 2.3 uM). Agonist-dependent label, plus phosphomimetics | 25 | flag F7 |
| D7 | 63 rows kept with a *guessed* numbering frame (`typo` / `isoform`), 25 non-human rows whose wild type differs from the human residue at the mapped position, 15 chimera / AChBP / crystal-structure rows, 15 rows labelled from clinical technique only (RNS, EMG, video-EEG) | 118 | flags F4-F8 |
| D8 | Cross-species twins: 43 residues are present in two species; 9 of 43 (21 %) carry different labels (e.g. alpha4 S280F: human GOF, mouse GOF, rat LOF; alpha1 E45R: human LOF, mouse GOF) | 18 | class C (kept) |
| D9 | 526 of 943 rows cite papers without PMC full text, so they cannot be checked against an open-access source | 526 | `datacheck/verify_v3/pmid_pmc_map.json` |

**Ollama check (qwen2.5:7b, blind: it never saw our label).** Pipeline: find the variant in the PMC text (one/three-letter codes, reported + mapped numbering), send only the excerpts, ask for the paper's effect plus a verbatim quote, verify the quote programmatically. 417 rows (58 papers) were checkable: **182 agree (44 %), 123 unclear (30 %), 112 disagree (27 %)**. I read all 41 disagreements that came with a full-sentence quote: almost all were the 7B model misreading EC50 tables or answering for a different mutant (e.g. alpha1 V46I/L, E45 series, R209 series, P211A were *correct* in the table). The real problems it exposed were structural (D5, D6) rather than random label errors. Conclusion: the labels that *can* be checked are largely right; the table's risks are D1-D8. Treat the verdict table as a pre-filter, not as ground truth (`datacheck/verify_v3/verdict_table.csv`).

Effect of the flagged rows on the model (final ET + both neighbour blocks, 10 seeds, test = the 669 unflagged rows in every arm): all rows in training 0.7032 macro; drop pharmacology rows -0.0003; drop bogus-PMID rows -0.0001; drop guessed numbering +/-0; drop everything flagged (669 train rows) **0.7126 (+0.0095, p = 0.015)**. So the noisy rows do not help, and removing them costs nothing.

## 2. Leakage and "cheating" other than paper grouping
No label-derived feature was found: the 82 base features are label-free (cache == fresh build, 82 columns = 75 base + GNM gating + allosteric interaction); the sequence and 3-D neighbour blocks read labels only from the training fold, with leave-self-out for training rows (code read + tests exist). Things that still inflate or mislead the headline:

| # | issue | size |
|---|---|---|
| L1 | **A no-ML baseline already reaches 83 % of the headline**: "copy the label of the nearest labelled variant in the same gene" = macro 0.578 / micro 0.601 vs final ET 0.696 / 0.721 (gene-majority baseline 0.362) | `scripts/audit_extra_leak_checks.py` |
| L2 | **Same-residue / same-region leakage**: keeping every substitution of a residue together (position-grouped CV) the final model drops from 0.697 to **0.618** (base without encodings 0.674 -> 0.595); keeping an 11-residue window of a gene together: **0.602** (base 0.585) | `results/audit_extra_leak_checks.json` |
| L3 | **Seed-to-seed SD (0.007) understates the real uncertainty ~4x**: row-bootstrap 95 % CI of the headline is 0.663-0.725. Seeds reshuffle the same 943 rows, so paired p-values over seeds (used in Runs 45-67) treat correlated replicates as independent. Differences below ~0.02 are not distinguishable from noise | audit script |
| L4 | **Selection on the evaluation data**: ~66 runs x many arms were screened on the same 943 rows, and hyper-parameters / feature blocks were chosen on seeds 0-9 and "confirmed" on seeds 10-19 of the *same rows*. No data-level hold-out exists. Expect the true figure to be lower than 0.696 | by design |
| L5 | 51 % of rows are two genes (CHRNA1 253, CHRNA7 228); 7 genes have <= 12 rows. Random CV mostly measures within-gene interpolation. Gene-level leakage is therefore not a bug but the question being answered: leave-gene-out stays ~0.51 (earlier runs) and the encodings do not help there | `value_counts` |
| L6 | Cross-species twins (D8) hand the model a 79 %-accurate label for 87 rows; Run 92's twin-removal test showed the effect is small, so this is a caveat only | `results/enc_twins.json` |
| L7 | ESM-2 PCA is fitted on all rows including test folds (label-free; removing it changes F1 by <= 0.004) and `load_plus` trusts `results/<ver>_X.npz` by row count only - a regenerated table of equal length would silently pair the wrong features (use `audit_cache_vs_fresh.py` after any table change) | known |
| L8 | New rows were labelled with threshold rules that **drop the grey zone** (1.5-3x, 1/3-0.67x): the added classes are cleaner than reality, which makes new rows easier than old ones. Not a leak, but it inflates CV on the 180 added rows | `new_literature/README.md` |

Code / documentation issues found while reading:
* `VEP Nachr2/CLAUDE.md` still says "CV: nested leave-one-subunit-out ... no gene leakage" while every reported number is random 5-fold; the 75-feature statement is stale (82 are used).
* `load_mutation_data()` with default arguments silently loads `final_mapped.csv` (the old 893-row table), not the table the headline uses.
* The reference-wild-type safety net in `loader.py` is wrapped in `except Exception: pass`, so any failure there is invisible; the loader also warns about `CHRNA8` (chick-only gene) and silently drops 43 rows with missing essential values.
* `make_paper_group_key` chains papers through multi-PMID cells: 120 groups, the largest holds 221 rows (23.4 %) - relevant if paper-grouped CV is revived.
* `normalize_positions.py` guesses `typo` (+/-5) and `isoform` (+15..40) frames; the new-row QA drops such rows but the 63 old ones were kept.

## 3. The v4 table (`VEP Nachr2/data/raw/plus4/final_mapped.xlsx`, 930 rows after load/dedupe)
v3 minus the 49 conflict rows (classes A/B/D), PMID clean-up (8 bogus PMIDs removed, 26340455 -> 26340537; 3 rows with no valid source moved to `data_curation/excluded/no_valid_source_rows.csv`), plus 19 hand-verified rows from the hunt and 3 rows recovered by same-paper numbering votes. Build: `scripts/assemble_new_rows_v4.py` + `scripts/build_final_plus4.py`, features `scripts/build_plus_features.py plus4 plus3` (reuses the ESM-2 effect scores, 20 s instead of >1.5 h).
* **CV is unchanged by the clean-up**: final ET + both blocks, 10 seeds: v3 (943 rows) macro 0.6968 / micro 0.7214; v4 (930 rows) macro 0.6937 / micro 0.7171 (`scripts/audit_plus4_ab.py`). Removing 30 arbitrary-label conflict rows and 3 sourceless rows costs nothing measurable.
* **Prospective test on genuinely new rows (the real answer to "does it generalise?")**: the 19 hunt rows were found after every model-selection step. Trained on the other 911 rows, the final ET predicts them with **accuracy 0.37 / macro-F1 0.29 (majority-class accuracy 0.47)** - near chance, versus 0.72 / 0.70 in random CV. n = 19 from 6 papers, so the interval is wide (7/19 correct), but the direction agrees with L1-L3: the headline measures interpolation inside papers/regions already in the table, not prediction for a new study (`results/audit_prospective_hunt_rows.csv`).

## 4. Data hunt (details: `data_hunt/README.md`)
Everything reviewed is logged in `data_hunt/papers_ledger.csv` (~11.5 k papers) and `data_hunt/hunt_log.csv`. Result: 5418 unseen PubMed candidates, 2207 with PMC text, 608 passed the nAChR + mutation filter, 61 held >= 3 validated variants; after hand review 34 rows were verified (19 new in v4, 10 corroborations that all agreed with the table, 2 dropped by numbering QA, 2 held for the next build in `pending_hunt_20261214b.csv`). Author-based discovery over 62 mutagenesis labs found nothing unseen; the 144 pending scraper rows are mostly unusable (87 have no wild-type match at the reported position).

## 5. Decisions for you
1. Adopt `plus4` as the training table (flags file lets you also drop the 251 flagged rows; that cost nothing on the clean test rows and gained +0.01).
2. Cross-species disagreements (class C, 18 rows) - kept; `--drop-cross-species` removes them.
3. Resolve the four class-B conflicts (alpha1 E45R, P272V, delta D140N, alpha1 D138E) from the papers if you want them back.
4. Find the real sources of the three sourceless alpha7 rows (E93A, V251T, P491A).
5. Report the 0.70 headline together with L1-L3 and the prospective result.

---

## 6. Follow-up (same day): cys-loop augmentation, harsher Ollama check, micro- vs macro-F1, new data problems, more hunting

### 6.1 Micro-F1 vs macro-F1 (supervisor question) - `VEP Nachr2/scripts/audit_micro_macro.py`, `audit_micro_macro_extra.py`
Final ExtraTrees pipeline, plus3 table (943 rows: LOF 48.4 % / NNE 26.4 % / GOF 25.2 %), 10 seeds, pooled out-of-fold predictions. Reviewed by the opus advisor (three corrections adopted: exact decomposition, "micro is insensitive to moving correct predictions between classes" instead of "blind", chance-corrected baseline).

| quantity | value |
|---|---:|
| micro-F1 (= accuracy) | 0.7240 |
| macro-F1 (mean of the 3 per-class F1) | 0.7004 |
| gap micro - macro | +0.0236 (row-bootstrap 95 % CI +0.014 .. +0.035) |
| balanced accuracy / MCC / Cohen kappa | 0.6955 / 0.5595 / 0.5586 |
| per-class F1 LOF / NNE / GOF | 0.794 / 0.659 / 0.648 |
| per-class recall LOF / NNE / GOF | 0.821 / 0.653 / 0.613 |
| predicted class share LOF / NNE / GOF | 0.516 / 0.259 / 0.225 (true .484 / .264 / .252) |

Exact split: `micro - macro = sum_c s_c (R_c - F1_c) + 3 Cov(s_c, F1_c)` = 0.0023 + 0.0212, where the second term equals `sum_c (s_c - 1/3) F1_c`. Both terms vanish when classes are balanced or per-class F1 are equal. The supervisor is right in general (micro = accuracy = sum_c share_c * recall_c is dominated by the largest class); it is small here because (a) imbalance is mild (1.9 : 1) and (b) the model is similarly good on the three classes.

Same out-of-fold predictions, test rows resampled to a target LOF share (other two classes equal; the model is not retrained):

| LOF share | micro | macro | micro - macro | always-LOF micro / macro |
|---:|---:|---:|---:|---:|
| 0.333 | 0.695 | 0.693 | +0.002 | 0.333 / 0.167 |
| 0.484 (ours) | 0.723 | 0.699 | +0.024 | 0.484 / 0.217 |
| 0.700 | 0.764 | 0.670 | +0.094 | 0.700 / 0.275 |
| 0.900 | 0.802 | 0.547 | +0.255 | 0.900 / 0.316 |

Class weighting (`balanced_subsample` vs none, paired over 10 seeds): macro 0.7004 vs 0.6920 (+0.0084, p = 0.003, 9/10 seeds); micro 0.7240 vs 0.7224 (+0.0016, p = 0.43). Pooled vs per-fold-averaged macro-F1: 0.7004 vs 0.7002. Recommendation: macro-F1 primary, per-class F1, balanced accuracy and MCC next to it, and always quote the always-majority baseline beside micro-F1 (0.48).

### 6.2 Cys-loop (GABRB3, Absalom 2022 PMID 35383156) training-only augmentation
* Labels: the paper's own "Functional consequence" column (Gain / Loss / Neutral -> GOF / LOF / NNE); 50/51 re-derived from the Source Data EC50s. Rows are mapped onto human CHRNA7 by structure alignment; gene one-hot zeroed; never in a test fold.
* Similarity (global BLOSUM62 alignment, identity over the shorter sequence): nAChR vs nAChR 30-68 % (median 40 %); GABRB3 vs nAChR 20-26 % (median 22 %, best CHRNA2); GlyR a1 vs nAChR median 23 %. So GABRB3 lies outside the most distant nAChR pair. TM-score 0.76 (GABRB3 4COF -> alpha7 7EKT) means "same fold" (>0.5 is the same-fold threshold), not 76 % mapping accuracy; 94 % of aligned residues are within 4 A, but only 15 of 45 GABRB3 rows keep the identical wild-type residue in alpha7 and 18 are "weak".
* Earlier "small improvement" = 5-seed paper-CV random forest 0.469 -> 0.486 (seed SD 0.023): noise. 10-seed tests: standard CV, base features (Run 48): ET -0.007..-0.005, RF +0.000..+0.0015, CatBoost +0.001..-0.007; paper CV: ET +0.003 / +0.001, CatBoost -0.005 / +0.0005.
* Final pipeline (plus5 table + both neighbour blocks, 10 seeds, `scripts/audit_cysloop_final.py`):

| arm | n aug | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | delta macro | p (aug > base) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base (no aug) | 0 | 0.7043 | 0.7252 | 0.7252 | 0.677 | 0.791 | 0.646 | | |
| aug rows, trees only | 47 | 0.6968 | 0.7177 | 0.7177 | 0.673 | 0.783 | 0.634 | -0.0075 | 1.000 |
| aug rows also as neighbours | 47 | 0.7009 | 0.7208 | 0.7208 | 0.680 | 0.784 | 0.639 | -0.0034 | 0.956 |
| strict rows (identical wt / core) as neighbours | 29 | 0.7039 | 0.7233 | 0.7233 | 0.678 | 0.786 | 0.648 | -0.0004 | 0.593 |
| same 47 rows, labels shuffled (control) | 47 | 0.7060 | 0.7259 | 0.7259 | 0.681 | 0.789 | 0.648 | +0.0017 | 0.142 |

Real labels do worse than shuffled ones: no label information transfers. Conclusion: more homolog rows would not raise the score; the Run 67 learning curve says +0.02-0.03 macro per +20 % real nAChR rows.

### 6.3 Harsher Ollama check - `datacheck/verify_v3/05_harsh.py` (abandoned), `06_harsh27b.py`, `07_harsh_summary.py`
* A hostile "refute the database label" prompt on qwen2.5:7b is useless: on true labels and deliberately wrong (planted) labels it answered CONTRADICTED alike (6/6 calls, `harsh_adversarial_smoke_3rows.jsonl`).
* Replacement: qwen3.8:27b, blind (label hidden), strict class rules (>=3-fold / 0.67-1.5-fold), verdict counts only if its quote is found verbatim in the paper and contains a number or effect word. Queue: the 112 rows the first 7B pass called DISAGREE, 40 agree-controls, then the 123 unclear rows. ~100-250 s per row on this laptop GPU, resumable; interim table `harsh27b_table.csv` (re-run `07_harsh_summary.py`).
* Interim (first 37 DISAGREE rows): 9 agree with the database (the 7B misread them), 7 still disagree with a verified quote, 19 unknown, 2 no verified evidence. Genuine disagreements so far: alpha1 T150A (db LOF, paper "relatively modest effects"), alpha1 C222A (db GOF, "little effect"), alpha1 F414A (db GOF, EC50 1.7-fold lower = "subtle gain", grey zone by the project's own >=3-fold rule; F233A is 2.9-fold and also GOF), alpha7 G212V, alpha4 W88A (Imax down by <= half), beta2 L121C.

### 6.4 New data problems found in this pass
* **Chunker bug (fixed)**: `vlib.jats_chunks` ignored tables stored in `<floats-group>` outside `<body>` (803 of ~5091 cached PMC XMLs), so tables of those papers were missing from the verifier excerpts, the candidate scan and the gap analysis. Fixed; rescan: 69 papers with >= 3 validated tokens (was 61).
* **F9 engineered-background rows (62 rows)**: PMID 20650284 (alpha7 Cys scan: every row is a double mutant on the C116S Cys-null background; the paper rates the ACh response +...+++++, the table labels 29 of them LOF incl. "++++" and "+++"), 26742843 (Cys mutants, same background), 35600303 (rat alpha4beta2 with alpha4 L9'A as "wild type"), 24886653 (beta3 V9'S GOF co-subunit in every receptor). Dropping them from training: macro -0.0005 (no effect, p = 0.62), dropping ALL flagged rows (F3-F9; test = the unflagged rows only): +0.0050, p = 0.011; dropping only F3 (pharmacology): -0.0053 (`audit_background_rows.py`).
* Flags now: F3 ligand pharmacology 155, F9 62, F6 guessed numbering 61, F5 non-human wt mismatch 25, F7 phospho 25, F8 clinical-only 16, F4 chimera/non-nAChR 14; 302 of 950 plus5 rows carry >= 1 flag (`datacheck/output/plus5_row_flags.xlsx`).

### 6.5 Hunt (see `data_hunt/README.md` and `papers_ledger.csv`)
* plus5 table = plus4 + 20 rows (`data/raw/plus5/`, 950 rows): human alpha1 M4 Ala-scan (JBC 2020, PMID 32527728; T422A LOF, L410A/L411A/H408A/Y401A/C418A/Y277A NNE), human beta/delta/epsilon M4 (PMID 35679899), beta1 L9'S GOF (PMID 43104092), epsilon D138R / R218D LOF (PMID 29367459). Headline CV plus4 -> plus5: macro 0.6937 -> 0.7061, micro 0.7171 -> 0.7264 (10 seeds); NOT like-for-like (test rows changed, the new rows are mostly easy M4 NNE).
* Waiting for plus6: `pending_hunt_20261214e.csv` (rat alpha7 G152K GOF, rat alpha4 K158G LOF, PMID 22296725) and `pending_hunt_20261214f.csv` (99 rows from the supplementary Tables S1-S4 of PMID 35679899: 97 NNE; flag as a bulk Ala-scan cluster and report results with and without it).
* New source that works: Europe PMC `.../rest/<PMCID>/supplementaryFiles` (official endpoint, OA articles only; PMC web downloads are behind a CAPTCHA and are not used). `data_hunt/fetch_supp.py` pulls supplements for all table papers and scanned candidates (`supp_index.csv`, `supp/<PMCID>/`).
* Dead ends logged: Europe PMC preprints (0 usable), Semantic Scholar open-access PDF links for the 362 abstract-only nicotinic-mutation papers (1 PDF in 241 tries: 403s / landing pages), alpha4beta2 MA-helix Ala scan PMID 38132895 (L9'A background + paired alpha4/beta2 mutations), CHRNB4 rare variants PMID 24804708 (EC50 NS but surface expression 0.16-0.4x).
