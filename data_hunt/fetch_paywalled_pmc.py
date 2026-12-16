"""Fetch full text for ledger papers marked inaccessible_paywalled that DO have a PMC id (esummary lookup -> _paywalled_now_pmc.json).
XML via efetch (20/call); papers whose XML has no <body> get the PMC website HTML. Same caches as the other fetchers. Resumable.
python -I -X utf8 data_hunt/fetch_paywalled_pmc.py"""
import sys, time, re, json
from pathlib import Path
import xml.etree.ElementTree as ET
import requests
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
XMLD = REPO / "VEP Nachr2/data/raw/literature/xml"; HTMLD = REPO / "VEP Nachr2/data/raw/literature/html"; XMLD.mkdir(parents=True, exist_ok=True); HTMLD.mkdir(exist_ok=True)
ids = sorted(set(json.load(open(HERE / "_paywalled_now_pmc.json")).values()))
todo = [p for p in ids if not (XMLD / f"{p}.xml").exists()]
print(len(ids), "ids;", len(todo), "xml to fetch", flush=True); nobody = []
for i in range(0, len(todo), 20):
    b = todo[i:i + 20]
    for t in range(4):
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params={"db": "pmc", "id": ",".join(x.replace("PMC", "") for x in b), "retmode": "xml", "tool": "vep-nachr-hunt"}, timeout=180)
            if r.status_code == 200 and "<article" in r.text[:5000]: break
        except Exception: pass
        time.sleep(5 * (t + 1))
    else: continue
    try: root = ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", r.text))
    except ET.ParseError: continue
    for art in root.findall("article"):
        pm = None
        for aid in art.iter("article-id"):
            if aid.get("pub-id-type") in ("pmc", "pmcid", "pmc-uid"):
                v = (aid.text or "").strip(); pm = v if v.startswith("PMC") else "PMC" + v
                if aid.get("pub-id-type") == "pmc": break
        if pm:
            (XMLD / f"{pm}.xml").write_text(ET.tostring(art, encoding="unicode"), encoding="utf-8")
    time.sleep(0.5)
for p in ids:
    f = XMLD / f"{p}.xml"
    if not f.exists() or "<body" not in f.read_text(encoding="utf-8", errors="ignore"): nobody.append(p)
(HERE / "_nobody_paywalled.txt").write_text("\n".join(nobody)); print(len(nobody), "without body -> HTML", flush=True)
ses = requests.Session(); ses.headers["User-Agent"] = "Mozilla/5.0 (research script)"; ok = 0
for n, pmc in enumerate(nobody):
    f = HTMLD / f"{pmc}.html"
    if f.exists() and f.stat().st_size > 5000: ok += 1; continue
    for t in range(3):
        try:
            r = ses.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/", timeout=60)
            if r.status_code == 200 and len(r.text) > 5000: f.write_text(r.text, encoding="utf-8"); ok += 1; break
            if r.status_code in (403, 429): time.sleep(20)
        except Exception: time.sleep(5)
        time.sleep(2)
    if n % 25 == 0: print(n, "/", len(nobody), "html ok", ok, flush=True)
    time.sleep(0.7)
print("done; html ok", ok)
