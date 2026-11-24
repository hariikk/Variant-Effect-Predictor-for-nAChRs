# datascraper_results

Self-contained snapshot of everything the datascrapers have seen.
A new scraper should load `papers_seen.csv` and skip anything where
`do_not_fetch == True` before spending time on fetching.

| file | contents |
|---|---|
| `nachr_mouse_worklist.xlsx` | mouse-stage candidate papers (Worklist + Rejected) |
| `nachr_human_worklist.xlsx` | human-stage candidate papers (Worklist + Rejected) |
| `papers_seen.xlsx` | union of all papers, human-readable |
| `papers_seen.csv` | same union, machine-readable |

`papers_seen` columns: `pmid, doi, title, year, journal, statuses, sources,
n_sources, have_data, do_not_fetch`.

Regenerate with `python data_curation/build_paper_filter.py`.
