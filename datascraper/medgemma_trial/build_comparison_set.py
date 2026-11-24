"""
Build a 50-paper comparison set for the MedGemma-vs-baseline extraction test.

Picks the 50 papers with the most curated mutation rows *that also have full text
available* (PMC open-access or Unpaywall), so the extraction actually has text to
read. Writes:

  medgemma_trial/50_papers.csv   candidate list (pmid, doi)
  medgemma_trial/gold_set.xlsx   gold mutations (pmid, subunit, position, wt, mt, effect)

The gold uses the RAW reported position (the paper's own numbering), which is what
an LLM reading the paper would report.

Run: python datascraper/medgemma_trial/build_comparison_set.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

TRIAL = Path(__file__).resolve().parent
RAW = TRIAL.parent.parent / "data_curation" / "raw"
AMINO = set("ACDEFGHIKLMNPQRSTVWY")
GOOD_EFFECT = {"LOF", "GOF", "No net effect"}

import extract  # reuse its fixed fetch_fulltext


def norm_doi(v):
    if pd.isna(v):
        return ""
    s = str(v).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def main():
    frames = []
    for f in ["human_batch1.xlsx", "human_batch2.xlsx", "mouse.xlsx"]:
        d = pd.read_excel(RAW / f, dtype=object)
        d = d.rename(columns={"Speices": "Species"})
        d["source"] = f
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    def clean_pmid(v):
        if pd.isna(v):
            return ""
        s = re.sub(r"\.0$", "", str(v).strip())
        return s if s.isdigit() else ""

    df["pmid"] = df["Reference(PMID)"].map(clean_pmid)
    df["doi"] = df["DOI"].map(norm_doi)
    df["subunit"] = df["nAChR subunit"].astype(str).str.strip().str.upper()
    df["aa_position"] = df["AA position"].astype(str).str.strip()
    df["initial_aa"] = df["Initial AA"].astype(str).str.strip().str.upper()
    df["new_aa"] = df["New AA"].astype(str).str.strip().str.upper()
    df["effect"] = df["Effect"].astype(str).str.strip()

    sub = df[
        (df["Modification type"].astype(str).str.strip().str.lower() == "substitution")
        & (df["pmid"].str.len() > 0)
        & (df["subunit"].str.match(r"^CHRN[A-Z0-9]+$"))
        & (df["aa_position"].str.match(r"^\d+$"))
        & (df["initial_aa"].isin(AMINO))
        & (df["new_aa"].isin(AMINO))
        & (df["effect"].isin(GOOD_EFFECT))
    ]

    counts = sub["pmid"].value_counts()
    dois = sub.groupby("pmid")["doi"].first()

    # iterate down the row-count ranking, keeping papers with full text
    selected = []
    for pmid in counts.index:
        if len(selected) >= 50:
            break
        doi = dois.get(pmid, "")
        text = extract.fetch_fulltext(str(pmid), str(doi or ""))
        if text:
            selected.append(pmid)
            print(f"  + PMID {pmid}  ({counts[pmid]} rows, {len(text)} chars)")
        else:
            print(f"  - PMID {pmid}  ({counts[pmid]} rows, no full text)")
        time.sleep(0.5)  # be polite to NCBI/Unpaywall

    sub50 = sub[sub["pmid"].isin(selected)]
    papers = sub50.groupby("pmid").agg(doi=("doi", "first"), n_rows=("pmid", "size")).reset_index()
    papers = papers.set_index("pmid").loc[selected].reset_index()
    papers.to_csv(TRIAL / "50_papers.csv", index=False)

    gold = sub50[["pmid", "subunit", "aa_position", "initial_aa", "new_aa", "effect"]].copy()
    gold = gold.rename(columns={"pmid": "Reference(PMID)"})
    gold = gold.drop_duplicates().reset_index(drop=True)
    gold.to_excel(TRIAL / "gold_set.xlsx", index=False)

    print(f"\n{len(selected)} papers with full text | gold mutations: {len(gold)}")
    print(f"gold effects: {gold['effect'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
