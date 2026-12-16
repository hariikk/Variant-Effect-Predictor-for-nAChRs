# -*- coding: utf-8 -*-
"""Rank cached OA papers by sentences that state a functional effect of a single-residue substitution in a nicotinic receptor.
Output results/discovery/wide/sentence_scan.csv (pmcid, n_sent, sample).   python scripts/oa_sentence_scan.py"""
import re, sys, html, pathlib
import pandas as pd
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent; XMLD = ROOT / "data/raw/literature/xml"
SUB = re.compile(r"\b(?:[αβγδεɛ]|alpha\s?|beta\s?|gamma\s?|delta\s?|epsilon\s?)?[ACDEFGHIKLMNPQRSTVWY]\d{2,3}[ACDEFGHIKLMNPQRSTVWY]\b|\b(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\d{2,3}(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\b")
EFF = re.compile(r"EC\s?50|EC<sub>50|gain[- ]of[- ]function|loss[- ]of[- ]function|-?fold|desensiti|current amplitude|no (?:detectable |significant )?(?:response|current)|non-?functional|abolish|slow[- ]channel|fast[- ]channel|potentiat|sensitiv", re.I)
NA = re.compile(r"nicotinic|nAChR|acetylcholine receptor|AChR|CHRN", re.I)
BAD = re.compile(r"conotoxin|toxin|insect|aphid|Drosophila|nematode|elegans|GABA|glycine receptor|5-HT|P2X|NMDA|muscarinic", re.I)
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
rows = []
for f in sorted(XMLD.glob("PMC*.xml")):
    try: root = ET.fromstring(f.read_text(encoding="utf-8"))
    except Exception: continue
    title = txt(root.find(".//article-title")) if root.find(".//article-title") is not None else ""
    abs_ = txt(root.find(".//abstract")) if root.find(".//abstract") is not None else ""
    if not NA.search(title + " " + abs_) or BAD.search(title): continue
    sents = []
    for p in root.iter("p"):
        for s in re.split(r"(?<=[.])\s+", txt(p)):
            if 30 < len(s) < 600 and SUB.search(s) and EFF.search(s): sents.append(s)
    if sents: rows.append(dict(pmcid=f.stem, n_sent=len(sents), title=title[:110], sample=" || ".join(x[:260] for x in sents[:5])))
d = pd.DataFrame(rows).sort_values("n_sent", ascending=False); d.to_csv(ROOT / "results/discovery/wide/sentence_scan.csv", index=False)
print(len(d)); print(d[["pmcid", "n_sent", "title"]].head(40).to_string())
