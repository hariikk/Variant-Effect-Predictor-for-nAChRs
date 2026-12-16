"""Batched PMC OA XML fetch (20 ids per efetch call) for unseen PubMed candidates with a PMCID; writes the same cache as scripts/_pmc.py. Resumable.  python -I -X utf8 data_hunt/fetch_candidates_batch.py"""
import sys, time, re
from pathlib import Path
import xml.etree.ElementTree as ET
import requests, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
XMLD = REPO / "VEP Nachr2/data/raw/literature/xml"; XMLD.mkdir(parents=True, exist_ok=True)
c = pd.read_csv(HERE / "candidates_citations.csv", dtype=str).fillna("")
import re as _re
c = c[c.apply(lambda r: bool(_re.search(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*|myasthen", r.title + " " + r.abstract, _re.I)), axis=1)]
c = c[c.pmcid != ""].copy(); c["score"] = c.score.astype(int); c = c.sort_values("score", ascending=False)
todo = [p for p in c.pmcid if not (XMLD / f"{p}.xml").exists()]
print(len(todo), "to fetch", flush=True)
B = 20; got = 0
for i in range(0, len(todo), B):
    ids = todo[i:i + B]
    for t in range(4):
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params={"db": "pmc", "id": ",".join(x.replace("PMC", "") for x in ids), "retmode": "xml", "tool": "vep-nachr-hunt"}, timeout=180)
            if r.status_code == 200 and "<article" in r.text[:5000]: break
        except Exception: pass
        time.sleep(5 * (t + 1))
    else:
        continue
    try:
        root = ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", r.text))
    except ET.ParseError:
        continue
    for art in root.findall("article"):
        pm = None
        for aid in art.iter("article-id"):
            if aid.get("pub-id-type") in ("pmc", "pmcid", "pmc-uid"):
                v = (aid.text or "").strip(); pm = v if v.startswith("PMC") else "PMC" + v
                if aid.get("pub-id-type") == "pmc": break
        if pm:
            (XMLD / f"{pm}.xml").write_text(ET.tostring(art, encoding="unicode"), encoding="utf-8"); got += 1
    if (i // B) % 5 == 0: print(f"{i + len(ids)}/{len(todo)} saved {got}", flush=True)
    time.sleep(0.5)
print("done", got)
