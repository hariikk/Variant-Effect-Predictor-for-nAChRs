"""
Make every DOI (and PMID) cell a clickable hyperlink in every Excel file in the repo.

Rule: any .xlsx with a DOI/PMID column gets clickable links — no exceptions.
Run this after creating any new spreadsheet (or call the same logic in the writer).

Usage:
    python data_curation/make_dois_clickable.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font

sys.stdout.reconfigure(encoding="utf-8")

LINK_FONT = Font(color="0563C1", underline="single")
REPO = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".ipynb_checkpoints"}


def kind_of_header(name: str) -> str | None:
    n = str(name).strip().lower()
    if not n:
        return None
    if "doi" in n:
        return "doi"
    if "pmid" in n:
        return "pmid"
    return None


def url_for(kind: str, value) -> str | None:
    v = str(value).strip()
    if not v:
        return None
    if kind == "doi":
        if v.lower().startswith("http"):
            return v
        v = v.lower().replace("doi:", "").strip()
        return "https://doi.org/" + v if v else None
    # pmid
    v = v.split(".")[0].strip()
    return "https://pubmed.ncbi.nlm.nih.gov/" + v if v.isdigit() else None


def process(path: Path) -> int:
    wb = load_workbook(path)
    changed = 0
    for ws in wb.worksheets:
        header = {}
        for row in ws.iter_rows(min_row=1, max_row=1):
            for c in row:
                if c.value is not None:
                    header[c.column] = str(c.value).strip()
        for col, name in header.items():
            kind = kind_of_header(name)
            if not kind:
                continue
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(row=r, column=col)
                if cell.value is None or str(cell.value).strip() == "":
                    continue
                url = url_for(kind, cell.value)
                if url:
                    cell.hyperlink = url
                    cell.font = LINK_FONT
                    changed += 1
    wb.save(path)
    return changed


def main():
    files = []
    for dp, dn, fn in os.walk(REPO):
        p = Path(dp)
        if any(part in SKIP_DIRS for part in p.parts):
            dn[:] = []
            continue
        for f in fn:
            if f.startswith("~$"):  # Excel lock file
                continue
            if f.endswith((".xlsx", ".xlsm")):
                files.append(p / f)

    total = 0
    done = 0
    for f in sorted(files):
        try:
            n = process(f)
            if n:
                print(f"  {n:4d} links  {f.relative_to(REPO)}")
                total += n
            done += 1
        except Exception as e:
            print(f"  ERR  {f.relative_to(REPO)}: {type(e).__name__}: {e}")
    print(f"\nDone: {total} links across {done} files")


if __name__ == "__main__":
    main()
