# -*- coding: utf-8 -*-
"""Gating-equilibrium (Theta2 = beta2/alpha2) ratio extraction from Sine-lab style kinetic tables (human AChR in BOSC23 cells).
Rule: Theta2(mut)/Theta2(WT) >= 3 -> GOF ; <= 1/3 -> LOF ; 0.67-1.5 -> No net effect ; grey zones dropped.   -> data/raw/new_literature/candidates_theta.csv"""
import re, sys, pathlib, requests
import pandas as pd
from xml.etree import ElementTree as ET
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from _pmc import fetch_pmc_xml
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent
GENE = {"α": "CHRNA1", "β": "CHRNB1", "δ": "CHRND", "ε": "CHRNE", "ɛ": "CHRNE", "γ": "CHRNG"}
TOK = re.compile(r"^([αβγδεɛ])\s?([A-Z])(\d{1,3})([A-Z])$")
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
def num(s):
    s = s.replace(",", "").replace("\u2212", "-"); m = re.match(r"^\s*([0-9.]+)", s); return float(m.group(1)) if m else None
SPECS = [("PMC2483337", "18663134", "Human", "Single-channel recording (BOSC23/HEK, human adult AChR)"), ("PMC2229537", "12356851", "Human", "Single-channel recording (HEK293, human adult AChR)")]
rows = []
for pmc, pmid, sp, tech in SPECS:
    root = ET.fromstring(fetch_pmc_xml(pmc)); r_ = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", params={"db": "pubmed", "id": pmid, "retmode": "json"}, timeout=60).json()["result"][pmid]
    doi = next((x["value"] for x in r_["articleids"] if x["idtype"] == "doi"), ""); year = int(r_["pubdate"][:4])
    for tw in root.iter("table-wrap"):
        trs = [[txt(c) for c in tr if c.tag in ("td", "th")] for tr in tw.iter("tr")]
        col = None
        for r in trs[:4]:
            for j, c in enumerate(r):
                if re.fullmatch(r"[Θθ]\s?2", c.strip()): col = j
        if col is None: continue
        wt = next((num(r[col]) for r in trs if r and re.match(r"^(wild[- ]?type|wt)", r[0].strip(), re.I) and len(r) > col and num(r[col])), None)
        if not wt: continue
        for r in trs:
            if not r or len(r) <= col: continue
            m = TOK.match(r[0].strip())
            v = num(r[col])
            if not m or v is None: continue
            ratio = v / wt; lab = "GOF" if ratio >= 3 else "LOF" if ratio <= 1 / 3 else ("No net effect" if 0.67 <= ratio <= 1.5 else None)
            rows.append(dict(species=sp, gene=GENE[m.group(1)], native_pos=int(m.group(3)), wt=m.group(2), mt=m.group(4), effect=lab, label_basis="theta2_ratio(>=3 GOF,<=1/3 LOF,0.67-1.5 NNE)", fold_keq=ratio,
                             evidence=f"{pmc} {tw.get('id')}: " + " | ".join(r)[:200] + f" ; WT Theta2 {wt}", technique=tech, pmid=pmid, doi=doi, year=year, source_table=tw.get("id")))
d = pd.DataFrame(rows).drop_duplicates(["pmid", "gene", "native_pos", "wt", "mt"]); print(len(d), "parsed;", int(d.effect.notna().sum()), "labelled")
d[d.effect.notna()].to_csv(ROOT / "data/raw/new_literature/candidates_theta.csv", index=False)
print(d[["gene", "native_pos", "wt", "mt", "effect", "fold_keq", "pmid"]].round(3).to_string())
