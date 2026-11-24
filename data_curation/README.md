# data_curation — nAChR mutation data, cleanly organised

All hand-curated variant workbooks live here now. Nothing outside this folder
should be edited by hand.

```
data_curation/
├── raw/                         ← the three source workbooks (edit these)
│   ├── human_batch1.xlsx        (was  nachr_db_manual.xlsx)
│   ├── human_batch2.xlsx        (was  human_manual2.xlsx)
│   ├── mouse.xlsx               (was  mouse_data_manual.xlsx)
│   └── combined_raw_deduplicated.xlsx   ← generated, do not edit
├── cleaned/                     ← generated, model-ready
│   └── single_substitutions.xlsx
├── excluded/                    ← generated, kept for later use
│   ├── multi_mutation.xlsx
│   ├── other_non_substitution.xlsx
│   ├── ambiguous_effect.xlsx
│   └── effect_conflict.xlsx
├── paper_filter/                ← frozen inaccessible-paper snapshots
│   ├── inaccessible_mouse.xlsx
│   └── inaccessible_human.xlsx
├── datascraper_results/         ← everything the scrapers have seen
│   ├── nachr_mouse_worklist.xlsx
│   ├── nachr_human_worklist.xlsx
│   ├── papers_seen.xlsx         ← generated master
│   └── papers_seen.csv          ← generated, machine-readable
├── contradictions/
│   └── effect_conflicts_review.xlsx  ← 30 variants, clickable DOIs, manual review
├── references/
│   ├── nachr_mutations_by_gene.bib   ← 200 papers, gene `groups`, full metadata
│   ├── bib_report.csv
│   └── crossref_cache.json
├── clean.py
├── build_paper_filter.py
├── build_bib.py
└── build_contradictions.py
```

## Daily workflow

Add new rows to the three `raw/*.xlsx` files, then run:

```bash
python data_curation/clean.py
python data_curation/build_paper_filter.py
python data_curation/build_bib.py
python data_curation/build_contradictions.py
```

`clean.py` rebuilds `combined_raw_deduplicated.xlsx` and re-routes every row.
`build_paper_filter.py` refreshes the worklist snapshot and the seen-paper
index. `build_bib.py` rebuilds the gene-grouped reference library (Crossref +
PubMed, cached). `build_contradictions.py` rebuilds the manual-review sheet.

## What `clean.py` does

1. **Combine** the three workbooks (they share the same 14-column schema).
   Provenance is kept in `source_file` / `source_row`.
2. **Deduplicate** on the key you specified:
   `nAChR subunit + AA position + Initial AA + New AA + Effect`
   (case- and whitespace-insensitive). When a variant appears in several files,
   the row marked `Correct? = Yes` from the highest-priority source is kept;
   `duplicate_sources` and `n_sources` record where else it appeared.
3. **Route** every remaining row into exactly one bucket — nothing is silently
   dropped:

   | bucket | rule |
   |---|---|
   | `single_substitutions` | substitution, integer position, one valid AA → one valid AA |
   | `multi_mutation` | any `/ , ; \| +` separator in position / initial / new AA |
   | `other_non_substitution` | deletion, stop, frameshift, insertion, bad position, bad AA |
   | `ambiguous_effect` | single substitution but effect is `LOF/GOF` (no single label) |
   | `effect_conflict` | same species+gene+position+AA reported with two different effects |

4. **Normalise** the clean set: upstream header typo `Speices` → `Species`,
   trimmed strings, uppercase gene/AA codes, integer positions, canonical
   effect spelling (`LOF`, `GOF`, `No net effect`), DOI lowercased,
   `Correct? = CHECK` surfaced in `review_flag`.

### Multi-mutation rows

A double/triple mutant cannot be split into two rows — its effect belongs to the
combination (epistasis), not to either mutation alone. They are therefore held
out of training and parked in `excluded/multi_mutation.xlsx` for a possible
future combinatorial analysis. Current rows:

- `CHRNA7 132/133/134 V/R/W → I/Y/N` (LOF)
- `CHRNA7 272/214 A/N → C/S` (LOF)
- `CHRNA8 428,432,436 Q,E,S → R,R,R` (LOF) — `CHRNA8` is not one of the 16 canonical genes

## What `build_paper_filter.py` does

Unions every paper record in the project into
`datascraper_results/papers_seen.xlsx/.csv`, and refreshes copies of the two
worklists:

- the two frozen `inaccessible_*` snapshots
- both datascraper worklists (`Worklist` + `Rejected` sheets)
- both LLM-extraction outputs
- the three manual-data workbooks (papers already in the DB)

Keyed by PMID (preferred) and DOI. Two boolean columns answer the scraper's
question directly:

- `have_data` — this paper already contributed rows to the database
- `do_not_fetch` — already reviewed (inaccessible or data extracted); skip it

## What `build_bib.py` does

Builds `references/nachr_mutations_by_gene.bib` from every DOI in
`raw/combined_raw_deduplicated.xlsx`:

- **one entry per paper**, with `groups = {chrna4, chrnb2, …}` listing every
  gene that paper has a mutation for — so JabRef shows it under each gene
  without duplicating the entry;
- full metadata from **Crossref**, with a **PubMed** fallback for papers
  without a DOI;
- entries already present in `nachr mutations.bib` are reused verbatim, so
  existing citation keys keep working in LaTeX;
- 200 entries, 194 data-linked, 6 retained from the old bib. Metadata is cached
  in `crossref_cache.json`, so re-runs are instant.

A DOI typo was corrected during the build:
`10.1111/j.1469-7793.1998.655bb.x` → `…655ba.x`.

## What `build_contradictions.py` does

Reads `excluded/effect_conflict.xlsx` and writes
`contradictions/effect_conflicts_review.xlsx`:

- **Sheet `by_variant`** — one row per variant, effect/source/PMID/DOI/title
  side by side, clickable DOI and PubMed links, empty `review_note` column;
- **Sheet `all_rows`** — the raw 60 rows.

## Model-facing CSV

`VEP Nachr2/data/raw/final_mapped.csv` mirrors the `unique_variants` sheet.
`vep_nachr2/data/loader.py` reads it when present and falls back to XLSX.
Regenerate after re-merging:

```bash
cd "VEP Nachr2" && python scripts/export_final_csv.py
```

Verified: CSV and XLSX produce the same 760 rows with identical labels.

## Relationship to the training pipeline

`clean.py` is the curation front-end. The model's canonical input remains
`VEP Nachr2/data/raw/final_mapped.xlsx`, produced by
`VEP Nachr2/scripts/normalize_positions.py` from `merging_data/final.xlsx`.
The existing loader applies its own substitution filter; this folder adds a
richer, non-lossy split (multi-mutations and ambiguous effects are preserved
separately) without changing that pipeline.

Counts are staged, so don't compare across stages:

| stage | rows |
|---|---|
| source workbooks | 1192 |
| unique by gene+position+initial+new+effect | 874 |
| clean single substitutions (this folder) | 763 |
| what the training loader actually returns | **760** |

The 760 comes from `final_mapped.xlsx`: 841 unique variants − 14 `LOF/GOF`
− 30 non-substitutions − 37 whose position mapping failed. The older
`797` figure in notes is stale; the current loader prints 760.
Any `700-ish` count is this training number, not the 823 formerly shown here
(823 double-counted 30 variants that carry contradictory effect labels — now
diverted to `excluded/effect_conflict.xlsx`).

## CSV or XLSX?

- **XLSX** for anything a human edits: the three `raw/*.xlsx` workbooks. Multiple
  sheets, filters, freeze panes, comments, no quoting/encoding traps.
- **CSV** for anything a script consumes: `papers_seen.csv`, DOI lists, dedupe
  indices. Plain text diffs in git, no Excel lock files, loads instantly.

Both `papers_seen` formats are written: the `.xlsx` for you to inspect, the
`.csv` for the new scraper to read. One master, one export — never edit the CSV.
