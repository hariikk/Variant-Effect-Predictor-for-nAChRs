"""
build_paper_filter.py — build the "already seen" paper index for future scrapers.

A new datascraper should never re-fetch a paper we already have data from, or one
a human already reviewed and marked inaccessible. This script unions every paper
record scattered across the project into one table with stable PMID/DOI keys:

    data_curation/paper_filter/inaccessible_mouse.xlsx   (frozen snapshot)
    data_curation/paper_filter/inaccessible_human.xlsx   (frozen snapshot)
    datascraper/output/nachr_mouse_worklist.xlsx         (Worklist + Rejected)
    datascraper/human_automation/output/nachr_human_worklist.xlsx
    datascraper/a try/extracted_mutations.xlsx
    datascraper/human_automation/extracted_human_mutations.xlsx
    data_curation/raw/*.xlsx                             (papers behind the data)

Outputs:
    datascraper_results/papers_seen.xlsx   ← human-readable master
    datascraper_results/papers_seen.csv    ← machine-readable copy for scripts
    datascraper_results/nachr_*_worklist.xlsx  ← refreshed worklist copies

Columns:
    pmid, doi, title, year, journal, statuses, sources, n_sources,
    have_data   (paper already contributed rows to the manual DB / extraction)
    do_not_fetch(paper already reviewed — inaccessible or already data-extracted)

Usage:
    python data_curation/build_paper_filter.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

README = """# datascraper_results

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
"""

CURATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURATION_DIR.parent
PAPER_DIR = CURATION_DIR / "paper_filter"       # frozen inaccessible-paper snapshots
RESULTS_DIR = CURATION_DIR / "datascraper_results"  # worklists + seen index
RAW_DIR = CURATION_DIR / "raw"

WORKLISTS = [
    (REPO_ROOT / "datascraper/output/nachr_mouse_worklist.xlsx", "nachr_mouse_worklist.xlsx"),
    (REPO_ROOT / "datascraper/human_automation/output/nachr_human_worklist.xlsx", "nachr_human_worklist.xlsx"),
]

# Statuses that mean "we already have what we need from this paper".
HAVE_DATA = {"in_manual_db", "extracted"}
SKIP = HAVE_DATA | {"inaccessible"}


# -----------------------------------------------------------------------------
# normalisation
# -----------------------------------------------------------------------------

def norm_pmid(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    s = re.sub(r"\.0$", "", s)
    return s if s.isdigit() else ""


def norm_doi(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip().lower()
    s = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)
    return s


def tidy_text(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


# -----------------------------------------------------------------------------
# collecting
# -----------------------------------------------------------------------------

class PaperIndex:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def _key(self, pmid: str, doi: str) -> str:
        # PMID is the stable identifier; DOI is the fallback.
        return f"pmid:{pmid}" if pmid else f"doi:{doi}"

    def add(
        self,
        df: pd.DataFrame,
        source: str,
        status: str,
        pmid_col: str = "PMID",
        doi_col: str = "DOI",
        title_col: str = "Title",
        year_col: str = "Year",
        journal_col: str = "Journal",
    ):
        for _, r in df.iterrows():
            pmid = norm_pmid(r.get(pmid_col))
            doi = norm_doi(r.get(doi_col))
            if not pmid and not doi:
                continue
            key = self._key(pmid, doi)
            rec = self.rows.get(key)
            if rec is None:
                rec = {
                    "pmid": pmid,
                    "doi": doi,
                    "title": "",
                    "year": "",
                    "journal": "",
                    "statuses": set(),
                    "sources": set(),
                }
                self.rows[key] = rec
            # backfill identifiers from later sources
            rec["pmid"] = rec["pmid"] or pmid
            rec["doi"] = rec["doi"] or doi
            if not rec["title"]:
                rec["title"] = tidy_text(r.get(title_col))
            if not rec["year"]:
                rec["year"] = tidy_text(r.get(year_col))
            if not rec["journal"]:
                rec["journal"] = tidy_text(r.get(journal_col))
            rec["statuses"].add(status)
            rec["sources"].add(source)

    def to_frame(self) -> pd.DataFrame:
        out = []
        for rec in self.rows.values():
            statuses = ", ".join(sorted(rec["statuses"]))
            out.append({
                "pmid": rec["pmid"],
                "doi": rec["doi"],
                "title": rec["title"],
                "year": rec["year"],
                "journal": rec["journal"],
                "statuses": statuses,
                "sources": ", ".join(sorted(rec["sources"])),
                "n_sources": len(rec["sources"]),
                "have_data": bool(rec["statuses"] & HAVE_DATA),
                "do_not_fetch": bool(rec["statuses"] & SKIP),
            })
        return pd.DataFrame(out).sort_values(["pmid", "doi"]).reset_index(drop=True)


def read(path: Path, sheet=0) -> pd.DataFrame:
    if not path.exists():
        print(f"  ! missing, skipped: {path}")
        return pd.DataFrame()
    return pd.read_excel(path, sheet_name=sheet, dtype=object)


def main():
    idx = PaperIndex()

    # 1. Frozen inaccessible-paper snapshots (the papers a human already reviewed).
    idx.add(read(PAPER_DIR / "inaccessible_mouse.xlsx"), "inaccessible_mouse", "inaccessible")
    idx.add(read(PAPER_DIR / "inaccessible_human.xlsx"), "inaccessible_human", "inaccessible")

    # 2. Datascraper worklists — everything the search engines ever returned.
    for path, dest_name in WORKLISTS:
        label = "mouse_worklist" if "mouse" in dest_name else "human_worklist"
        wl = read(path, "Worklist")
        if len(wl):
            idx.add(wl, label, "worklist")
        rj = read(path, "Rejected")
        if len(rj):
            idx.add(rj, f"{label}_rejected", "rejected")

    # 3. LLM-extracted mutation rows — these papers yielded data.
    idx.add(
        read(REPO_ROOT / "datascraper/a try/extracted_mutations.xlsx"),
        "extracted_mouse", "extracted",
        pmid_col="Reference(PMID)",
    )
    idx.add(
        read(REPO_ROOT / "datascraper/human_automation/extracted_human_mutations.xlsx"),
        "extracted_human", "extracted",
        pmid_col="Reference(PMID)",
    )

    # 4. The manual-data workbooks — papers already in the database.
    for f in sorted(RAW_DIR.glob("human_batch*.xlsx")) + sorted(RAW_DIR.glob("mouse*.xlsx")):
        idx.add(read(f), f"manual_db:{f.stem}", "in_manual_db", pmid_col="Reference(PMID)")

    out = idx.to_frame()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_excel(RESULTS_DIR / "papers_seen.xlsx", index=False)
    out.to_csv(RESULTS_DIR / "papers_seen.csv", index=False, encoding="utf-8")

    # Refresh the worklist copies alongside the seen index.
    for path, dest_name in WORKLISTS:
        if path.exists():
            shutil.copy2(path, RESULTS_DIR / dest_name)
    (RESULTS_DIR / "README.md").write_text(README, encoding="utf-8")

    print(f"Union: {len(out)} unique papers  → datascraper_results/papers_seen.xlsx + .csv")
    print(f"  already have data (have_data=True): {int(out['have_data'].sum())}")
    print(f"  do not fetch  (do_not_fetch=True):  {int(out['do_not_fetch'].sum())}")
    print(f"  both PMID and DOI: {(out['pmid'].ne('') & out['doi'].ne('')).sum()}")
    print(f"  DOI only:          {(out['pmid'].eq('') & out['doi'].ne('')).sum()}")
    print(f"  PMID only:         {(out['pmid'].ne('') & out['doi'].eq('')).sum()}")
    print("\n  Status distribution:")
    for status, n in out["statuses"].value_counts().items():
        print(f"    {n:5d}  {status}")
    return out


if __name__ == "__main__":
    main()
