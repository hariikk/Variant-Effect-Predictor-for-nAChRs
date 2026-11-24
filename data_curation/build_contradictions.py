"""
build_contradictions.py — a review sheet for contradictory effect labels.

The 60 rows in excluded/effect_conflict.xlsx belong to 30 variants that two
sources label differently (GOF vs LOF, LOF vs No net effect, ...). This script
groups them one-row-per-variant, adds clickable DOI/PubMed links and paper
titles, and writes:

    data_curation/contradictions/effect_conflicts_review.xlsx

Sheet 1 (by_variant) is for manual review; Sheet 2 (all_rows) keeps the raw rows.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding="utf-8")

CURATION = Path(__file__).resolve().parent
SRC = CURATION / "excluded" / "effect_conflict.xlsx"
OUT_DIR = CURATION / "contradictions"
OUT = OUT_DIR / "effect_conflicts_review.xlsx"
CACHE = CURATION / "references" / "crossref_cache.json"


def norm_doi(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.lower().startswith("http"):
        return s
    s = s.lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def doi_url(doi: str) -> str:
    if not doi:
        return ""
    return doi if doi.lower().startswith("http") else f"https://doi.org/{doi}"


def pmid_url(pmid: str) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""


def titles_from_cache() -> dict[str, str]:
    if not CACHE.exists():
        return {}
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    out = {}
    for doi, msg in cache.items():
        if isinstance(msg, dict) and msg.get("title"):
            out[doi.lower()] = " ".join(msg["title"]).strip().rstrip(".")
    return out


def build():
    df = pd.read_excel(SRC, dtype=object)
    df["_pmid"] = df["Reference(PMID)"].map(
        lambda v: "" if pd.isna(v) else re.sub(r"\.0$", "", str(v).strip())
    )
    df["_doi"] = df["DOI"].map(norm_doi)
    titles = titles_from_cache()

    key_cols = ["Species", "nAChR subunit", "AA position", "Initial AA", "New AA"]
    rows = []
    for key, g in df.groupby(key_cols, dropna=False):
        g = g.sort_values("Effect")
        effects = g["Effect"].tolist()
        rec = dict(zip(key_cols, key))
        rec["n_labels"] = len(effects)
        for i, (_, r) in enumerate(g.iterrows(), start=1):
            rec[f"effect_{i}"] = r["Effect"]
            rec[f"source_{i}"] = r["source_file"]
            rec[f"pmid_{i}"] = r["_pmid"]
            rec[f"doi_{i}"] = r["_doi"]
            rec[f"title_{i}"] = titles.get(r["_doi"].lower(), "")
            rec[f"technique_{i}"] = r.get("Measuring Technique", "")
            rec[f"pathology_{i}"] = r.get("Pathology", "")
        rec["review_note"] = ""
        rows.append(rec)

    out = pd.DataFrame(rows)
    out = out.sort_values(["nAChR subunit", "AA position"]).reset_index(drop=True)

    # column order: identity, then side 1, side 2, …
    first = ["Species", "nAChR subunit", "AA position", "Initial AA", "New AA", "n_labels"]
    side_cols = [c for c in out.columns if re.match(r"(effect|source|pmid|doi|title|technique|pathology)_\d+$", c)]
    side_cols.sort(key=lambda c: (int(c.rsplit("_", 1)[1]), c.rsplit("_", 1)[0]))
    cols = [c for c in first if c in out.columns] + side_cols + ["review_note"]
    out = out[cols]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="by_variant", index=False)
        df.drop(columns=["_pmid", "_doi"]).to_excel(writer, sheet_name="all_rows", index=False)

    # ── formatting: clickable DOI/PMID cells, widths, freeze, filter ──
    wb = load_workbook(OUT)
    link_font = Font(color="0563C1", underline="single")
    header_fill = PatternFill("solid", fgColor="DDEBF7")

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            values = [str(c.value) for c in col if c.value is not None]
            width = min(60, max(10, max((len(v) for v in values), default=10) + 2))
            ws.column_dimensions[letter].width = width

        # turn DOI/PMID columns into hyperlinks
        header = {c.value: c.column for c in ws[1]}
        for name, idx in header.items():
            if not name:
                continue
            if str(name).startswith("doi_"):
                for r in range(2, ws.max_row + 1):
                    cell = ws.cell(row=r, column=idx)
                    if cell.value:
                        url = doi_url(str(cell.value))
                        cell.hyperlink = url
                        cell.font = link_font
                        cell.value = url
            elif str(name).startswith("pmid_"):
                for r in range(2, ws.max_row + 1):
                    cell = ws.cell(row=r, column=idx)
                    if cell.value:
                        url = pmid_url(str(cell.value))
                        cell.hyperlink = url
                        cell.font = link_font
                        cell.value = url

    wb.save(OUT)
    print(f"Wrote {OUT}")
    print(f"  variants: {len(out)} | rows reviewed: {len(df)}")
    print(f"  columns: {list(out.columns)}")
    return out


if __name__ == "__main__":
    build()
