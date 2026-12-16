# -*- coding: utf-8 -*-
"""Print captions + tables (flattened) of an Europe PMC OA article.  python scripts/lit_tables.py PMCID [maxchars]"""
import re, sys, html, requests
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
pmc = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
xml = requests.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML", timeout=120).text
root = ET.fromstring(xml)
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
n = 0
for tw in root.iter("table-wrap"):
    cap = txt(tw.find("caption")) if tw.find("caption") is not None else ""
    print(f"\n== TABLE: {cap[:300]}")
    for tr in tw.iter("tr"):
        cells = [txt(c) for c in tr if c.tag in ("td", "th")]
        if any(cells): print(" | ".join(cells)[:260]); n += len(cells)
    if n > mx: print("[truncated]"); break
