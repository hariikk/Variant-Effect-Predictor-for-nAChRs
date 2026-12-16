import re, sys, pathlib, html
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent; XMLD = ROOT / "data/raw/literature/xml"
G = re.compile(r"(α|alpha\s?)(9|10|6|5|2|3)\b|(β|beta\s?)(3)\b|CHRN(A9|A10|A6|A5|A2|A3|B3)\b")
SUB = re.compile(r"\b(?:[αβ]\d{0,2}|alpha\d?\s?|beta\d?\s?)?[ACDEFGHIKLMNPQRSTVWY]\d{2,3}[ACDEFGHIKLMNPQRSTVWY]\b")
EFF = re.compile(r"EC\s?50|gain[- ]of[- ]function|loss[- ]of[- ]function|-?fold|desensiti|current|no response|non-?functional|abolish|potentiat|sensitiv|expression|trafficking", re.I)
NA = re.compile(r"nicotinic|nAChR|acetylcholine receptor|AChR|CHRN", re.I)
BAD = re.compile(r"conotoxin|toxin|insect|aphid|Drosophila|nematode|elegans|GABA|glycine receptor|5-HT|P2X|NMDA|muscarinic", re.I)
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
out = {}
for f in sorted(XMLD.glob("PMC*.xml")):
    try: root = ET.fromstring(f.read_text(encoding="utf-8"))
    except Exception: continue
    t = txt(root.find(".//article-title")) if root.find(".//article-title") is not None else ""
    if BAD.search(t) or not NA.search(t + " " + (txt(root.find(".//abstract")) if root.find(".//abstract") is not None else "")): continue
    for p in root.iter("p"):
        for s in re.split(r"(?<=[.])\s+", txt(p)):
            if 30 < len(s) < 500 and G.search(s) and SUB.search(s) and EFF.search(s): out.setdefault((f.stem, t[:90]), []).append(s[:300])
for (pmc, t), ss in sorted(out.items(), key=lambda kv: -len(kv[1]))[:25]:
    print("####", pmc, len(ss), t)
    for s in ss[:3]: print("   -", s)
