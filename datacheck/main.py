"""
datacheck — audit curated nAChR variants against their source papers.

Pipeline:
  1. build_variants(): combine the three raw workbooks (unmapped/original
     positions), deduplicate, keep single-substitution rows.
  2. Group by PMID, fetch each paper's full text (PMC OA -> Unpaywall).
  3. Ask qwen2.5:7b to verify each recorded variant against the paper,
     flagging (a) double/triple mutants recorded as single, (b) position/AA
     mismatches, (c) effect mismatches.
  4. Write datacheck_report.xlsx (+ clickable DOIs) and a resume checkpoint.

Run:  python datacheck/main.py [--limit N] [--pmid X]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

import config
from paper_fetcher import PaperFetcher
from llm_checker import check_variants

AMINO = set("ACDEFGHIKLMNPQRSTVWY")
VALID_EFFECTS = {"LOF", "GOF", "No net effect"}
DEDUPE_COLS = ["Species", "nAChR subunit", "AA position", "Initial AA", "New AA", "Effect"]


def build_variants() -> pd.DataFrame:
    """Combine raw workbooks, dedupe, keep single-substitution rows."""
    frames = []
    for p in config.RAW_WORKBOOKS:
        df = pd.read_excel(p, dtype=object)
        df = df.rename(columns={"Speices": "Species"})
        df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")],
                     errors="ignore")
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)

    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(lambda v: v.strip() if isinstance(v, str) else v)

    # normalise key columns
    d["Species"] = d["Species"].str.title()
    d["nAChR subunit"] = d["nAChR subunit"].str.upper()
    d["Initial AA"] = d["Initial AA"].str.upper()
    d["New AA"] = d["New AA"].str.upper()
    d["Effect"] = d["Effect"].str.strip()

    # dedupe on the variant key
    d["_key"] = d[DEDUPE_COLS].astype(str).agg("|".join, axis=1)
    d = d.drop_duplicates(subset="_key", keep="first").drop(columns="_key")

    # single-substitution filter
    def is_single(r):
        pos = str(r["AA position"]).strip()
        wt = str(r["Initial AA"]).strip()
        mt = str(r["New AA"]).strip()
        eff = str(r["Effect"]).strip()
        if eff not in VALID_EFFECTS:
            return False
        if len(wt) != 1 or wt not in AMINO:
            return False
        if len(mt) != 1 or mt not in AMINO:
            return False
        try:
            int(pos)
        except (ValueError, TypeError):
            return False
        return True

    d = d[d.apply(is_single, axis=1)].reset_index(drop=True)

    # normalise PMID/DOI to clean strings
    d["PMID"] = d["Reference(PMID)"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    d["DOI"] = d["DOI"].astype(str).str.strip()

    return d


def _paper_key(row) -> str:
    pmid = str(row["PMID"]).strip()
    return pmid if pmid and pmid != "nan" else f"doi:{row['DOI']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="check only the first N papers")
    ap.add_argument("--pmid", default="", help="check only this PMID (debug)")
    args = ap.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_variants()
    print(f"single-substitution variants to check: {len(df)} "
          f"({df['Species'].value_counts().to_dict()})", flush=True)

    df["_paper"] = df.apply(_paper_key, axis=1)
    paper_groups = df.groupby("_paper", sort=False)

    # checkpoint
    ck = {"processed": {}, "inaccessible": {}}
    if config.CHECKPOINT_FILE.exists():
        ck = json.loads(config.CHECKPOINT_FILE.read_text(encoding="utf-8"))

    fetcher = PaperFetcher()
    results: list[dict] = []

    papers = list(paper_groups.groups.keys())
    if args.pmid:
        papers = [args.pmid]
    if args.limit:
        papers = papers[: args.limit]

    print(f"papers to check: {len(papers)}", flush=True)

    for pi, paper in enumerate(papers):
        if paper in ck["processed"] or paper in ck["inaccessible"]:
            continue
        group = paper_groups.get_group(paper)
        pmid = group["PMID"].iloc[0]
        doi = group["DOI"].iloc[0]
        if str(doi) in ("nan", "", "None"):
            doi = ""
        print(f"\n[{pi+1}/{len(papers)}] PMID {paper} — {len(group)} variants", flush=True)

        text, source = fetcher.fetch(pmid, doi)
        if not text:
            reason = source
            print(f"  inaccessible: {reason}", flush=True)
            ck["inaccessible"][paper] = {"reason": reason, "n": len(group)}
            for _, r in group.iterrows():
                results.append(_row(r, {"single_or_multi": "inaccessible",
                                        "note": reason}, source))
            _save(ck, results)
            continue

        # batch the variants into LLM calls
        variants = [
            {"id": f"V{j}", "species": r["Species"], "subunit": r["nAChR subunit"],
             "position": str(r["AA position"]), "wt": r["Initial AA"],
             "mt": r["New AA"], "effect": r["Effect"]}
            for j, (_, r) in enumerate(group.iterrows())
        ]
        verdicts: dict = {}
        for b in range(0, len(variants), config.VARIANTS_PER_CALL):
            batch = variants[b:b + config.VARIANTS_PER_CALL]
            batch_verdicts = check_variants(batch, text)
            verdicts.update(batch_verdicts)
            time.sleep(0.5)

        for j, (_, r) in enumerate(group.iterrows()):
            v = verdicts.get(f"V{j}", {})
            results.append(_row(r, v, source))

        ck["processed"][paper] = {"source": source, "n": len(group)}
        _save(ck, results)

    _write_report(results)
    print(f"\nDone. Report: {config.REPORT_EXCEL}")


def _row(r, verdict, source):
    return {
        "Species": r["Species"], "subunit": r["nAChR subunit"],
        "reported_position": r["AA position"], "wt": r["Initial AA"],
        "mt": r["New AA"], "effect": r["Effect"], "PMID": r["PMID"], "DOI": r["DOI"],
        "source": source,
        "single_or_multi": verdict.get("single_or_multi", ""),
        "mutation_correct": verdict.get("mutation_correct", ""),
        "effect_correct": verdict.get("effect_correct", ""),
        "actual": verdict.get("actual", verdict.get("error", verdict.get("note", ""))),
    }


def _save(ck, results):
    config.CHECKPOINT_FILE.write_text(json.dumps(ck, indent=1), encoding="utf-8")
    if results:
        pd.DataFrame(results).to_csv(config.OUTPUT_DIR / "datacheck_results.partial.csv",
                                     index=False)


def _write_report(results):
    if not results:
        print("no results to write")
        return
    df = pd.DataFrame(results)
    out = config.REPORT_EXCEL
    df.to_excel(out, index=False)

    # clickable DOIs / PMIDs
    from openpyxl import load_workbook
    from openpyxl.styles import Font
    wb = load_workbook(out)
    ws = wb.active
    link_font = Font(color="0563C1", underline="single")
    for col, name in enumerate(ws[1], start=1):
        hdr = str(name.value or "")
        if "PMID" in hdr or "DOI" in hdr:
            for row in range(2, ws.max_row + 1):
                c = ws.cell(row=row, column=col)
                v = str(c.value or "").strip()
                if not v or v == "nan":
                    continue
                url = (f"https://pubmed.ncbi.nlm.nih.gov/{v.split('.')[0]}"
                       if "PMID" in hdr and v.isdigit()
                       else f"https://doi.org/{v}" if "DOI" in hdr and v != "nan" else None)
                if url:
                    c.hyperlink = url
                    c.font = link_font
    wb.save(out)


if __name__ == "__main__":
    main()
