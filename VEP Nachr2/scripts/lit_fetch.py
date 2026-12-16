# -*- coding: utf-8 -*-
"""Fetch full text (Europe PMC OA XML) or abstract for PMIDs -> data/raw/literature/{pmid}.txt ; print variant-bearing sentences.
python scripts/lit_fetch.py PMID [PMID ...] [--grep REGEX]"""
import re, sys, json, requests
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent.parent / "data/raw/literature"; OUT.mkdir(parents=True, exist_ok=True)
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
SUB = re.compile(r"\b(?:p\.\(?)?(?:[ACDEFGHIKLMNPQRSTVWY]\d{1,4}[ACDEFGHIKLMNPQRSTVWY*]|(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\d{1,4}(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|\*|Ter))\b")
def get(pmid):
    f = OUT / f"{pmid}.txt"
    if f.exists(): return f.read_text(encoding="utf-8")
    r = requests.get(f"{EPMC}/search", params={"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json", "resultType": "core"}, timeout=60).json()["resultList"]["result"]
    if not r: return ""
    x = r[0]; pmc = x.get("pmcid"); txt = ""
    if pmc and x.get("isOpenAccess") == "Y":
        xml = requests.get(f"{EPMC}/{pmc}/fullTextXML", timeout=120).text
        txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<(sec|p|title|caption)[ >]", r"\n<\1 ", xml)))
        txt = txt.replace(" \n", "\n")
    head = f"TITLE: {x.get('title')}\nAUTHORS: {x.get('authorString')}\nJOURNAL: {x.get('journalInfo',{}).get('journal',{}).get('title')} {x.get('pubYear')}\nDOI: {x.get('doi')}\nPMCID: {pmc} OA={x.get('isOpenAccess')}\nABSTRACT: {x.get('abstractText')}\n\nFULLTEXT:\n"
    f.write_text(head + txt, encoding="utf-8"); return head + txt
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; pat = None
    if "--grep" in sys.argv: pat = re.compile(sys.argv[sys.argv.index("--grep") + 1], re.I); args = [a for a in args if a != sys.argv[sys.argv.index("--grep") + 1]]
    for p in args:
        t = get(p); print(f"===== {p} len={len(t)}"); print(t[:700].replace("\n", " | "))
        if pat:
            for s in re.split(r"(?<=[.;])\s+", t):
                if pat.search(s) and SUB.search(s): print(" -", s[:400])
