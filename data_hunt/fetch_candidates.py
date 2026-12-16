"""Fetch PMC OA XML for every unseen PubMed candidate that has a PMCID (cache: VEP Nachr2/data/raw/literature/xml). Resumable.  python -I data_hunt/fetch_candidates.py"""
import sys, time
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / "VEP Nachr2" / "scripts"))
from _pmc import fetch_pmc_xml, XMLD
c = pd.read_csv(HERE / "candidates_pubmed_unseen.csv", dtype=str).fillna("")
c = c[c.pmcid != ""].copy(); c["score"] = c.score.astype(int); c = c.sort_values("score", ascending=False)
n = 0; ok = 0
for _, r in c.iterrows():
    n += 1
    f = XMLD / f"{r.pmcid}.xml"
    if f.exists() and "<article" in f.read_text(encoding="utf-8")[:3000]: ok += 1; continue
    x = fetch_pmc_xml(r.pmcid); ok += bool(x)
    if n % 50 == 0: print(n, "/", len(c), "ok", ok, flush=True)
print("done", n, ok)
