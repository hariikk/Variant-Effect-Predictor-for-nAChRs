# -*- coding: utf-8 -*-
"""For each PMCID: list tables whose rows start with a single-point-mutation token (e.g. aT254S, E45I, R209K, 'alpha Y190F'); print header + rows.
python scripts/lit_mutrows.py PMC... [--max 40]"""
import re, sys, requests, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from _pmc import fetch_pmc_xml
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
MX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 40
if "--max" in sys.argv: args = [a for a in args if a != sys.argv[sys.argv.index("--max") + 1]]
TOK = re.compile(r"^(?:[αβγδεabgdeAB]\s?|alpha\s?|beta\s?|gamma\s?|delta\s?|epsilon\s?)?[A-Z]\d{1,3}[A-Z]$")
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
for pmc in args:
    xml = fetch_pmc_xml(pmc)
    if not xml: print("FETCH FAILED", pmc); continue
    root = ET.fromstring(xml); title = txt(root.find(".//article-title")) if root.find(".//article-title") is not None else ""
    print(f"\n######## {pmc} | {title[:120]}")
    for tw in root.iter("table-wrap"):
        rows = [[txt(c) for c in tr if c.tag in ("td", "th")] for tr in tw.iter("tr")]
        mut = [r for r in rows if r and TOK.match(r[0].replace("\u2212", "-"))]
        if len(mut) >= 2:
            cap = txt(tw.find("caption")) if tw.find("caption") is not None else ""
            hdr = [r for r in rows[:4] if r and not TOK.match(r[0])]
            print(f"-- TABLE {tw.get('id')}: {cap[:170]}")
            for h in hdr[:3]: print("   H:", " | ".join(h)[:230])
            for r in mut[:MX]: print("   ", " | ".join(r)[:230])
            if len(mut) > MX: print(f"   ... {len(mut)} mutant rows")
