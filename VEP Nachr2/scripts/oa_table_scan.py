# -*- coding: utf-8 -*-
"""Download Europe PMC OA XML for the OA candidate pool and rank by single-point-mutation table rows.  Output results/discovery/wide/oa_scan.csv
python scripts/oa_table_scan.py [--workers 3]"""
import re, sys, time, json, pathlib, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from _pmc import fetch_pmc_xml
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent; XMLD = ROOT / "data/raw/literature/xml"; XMLD.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); a = ap.parse_args()
TOK = re.compile(r"^(?:[αβγδεɛ]\s?|alpha\s?|beta\s?|gamma\s?|delta\s?|epsilon\s?)?[A-Z]\d{1,3}[A-Z]$")
pool = pd.read_csv(ROOT / "results/discovery/wide/oa_pool.csv", dtype=str)
out_csv = ROOT / "results/discovery/wide/oa_scan.csv"
done = set(pd.read_csv(out_csv, dtype=str).pmcid) if out_csv.exists() else set()
lock = threading.Lock(); rows = []
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
def work(r):
    pmc = r.pmcid; f = XMLD / f"{pmc}.xml"; fetch_pmc_xml(pmc)
    if not f.exists(): return dict(pmid=r.pmid, pmcid=pmc, year=r.year, title=r.title[:110], n_tables=-1, n_mut_rows=0, caps="")
    try: root = ET.fromstring(f.read_text(encoding="utf-8"))
    except Exception: return dict(pmid=r.pmid, pmcid=pmc, year=r.year, title=r.title[:110], n_tables=-2, n_mut_rows=0, caps="")
    nt = nm = 0; caps = []
    for tw in root.iter("table-wrap"):
        nt += 1; k = sum(1 for tr in tw.iter("tr") for c in [next((c for c in tr if c.tag in ("td", "th")), None)] if c is not None and TOK.match(txt(c).replace("\u2212", "-")))
        if k >= 2: nm += k; caps.append((txt(tw.find("caption")) if tw.find("caption") is not None else "")[:90])
    return dict(pmid=r.pmid, pmcid=pmc, year=r.year, title=r.title[:110], n_tables=nt, n_mut_rows=nm, caps=" || ".join(caps[:3]))
todo = [r for r in pool.itertuples() if r.pmcid not in done]; print("todo", len(todo), flush=True)
with ThreadPoolExecutor(a.workers) as ex:
    for i, res in enumerate(ex.map(work, todo)):
        rows.append(res)
        if i % 25 == 0:
            pd.concat([pd.read_csv(out_csv, dtype=str) if out_csv.exists() else pd.DataFrame(), pd.DataFrame(rows)]).drop_duplicates("pmcid", keep="last").to_csv(out_csv, index=False); rows_saved = len(rows); print(i, flush=True)
pd.concat([pd.read_csv(out_csv, dtype=str) if out_csv.exists() else pd.DataFrame(), pd.DataFrame(rows)]).drop_duplicates("pmcid", keep="last").to_csv(out_csv, index=False); print("done")
