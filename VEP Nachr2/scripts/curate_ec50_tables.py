# -*- coding: utf-8 -*-
"""EC50-ratio extraction from OA mutant tables (EC50 mut / EC50 WT computed here from the EC50 column; the paper's own fold column is NOT used because
direction conventions differ between tables).  Rule: ratio >= 3 -> LOF ; ratio <= 1/3 -> GOF ; 'No current' -> LOF ; NNE only when 0.67 <= ratio <= 1.5 AND the
paper does not flag the pEC50 as significantly different from WT; everything else is a grey zone and dropped.
Output: data/raw/new_literature/candidates_ec50.csv    python scripts/curate_ec50_tables.py"""
import re, sys, pathlib
import pandas as pd
from xml.etree import ElementTree as ET
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from _pmc import fetch_pmc_xml
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent
GENE = {"α": "CHRNA1", "β": "CHRNB1", "δ": "CHRND", "ε": "CHRNE", "ɛ": "CHRNE", "γ": "CHRNG"}
TOK = re.compile(r"^([αβγδεɛ])\s?([A-Z])(\d{1,3})([A-Z])$")
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
# pmc, pmid, doi, species, technique, tables: {id: (ec50_col, pec50_col)}
SPECS = [("PMC9260303", "35679899", "10.1016/j.jbc.2022.102104", "Human", "TEVC (oocytes), human adult muscle nAChR", {"tbl1": (1, 2), "tbl3": (2, 3)})]
rows = []
for pmc, pmid, doi, sp, tech, tabs in SPECS:
    root = ET.fromstring(fetch_pmc_xml(pmc)); year = 2022
    for tw in root.iter("table-wrap"):
        if tw.get("id") not in tabs: continue
        ec, pc = tabs[tw.get("id")]
        trs = [[txt(c) for c in tr if c.tag in ("td", "th")] for tr in tw.iter("tr")]
        wt = next(float(r[ec]) for r in trs if r and r[0].strip().upper() == "WT" and re.match(r"^[0-9.]+$", r[ec].strip()))
        for r in trs:
            if not r: continue
            m = TOK.match(r[0].replace("\u2212", "-").strip())
            if not m or len(r) <= max(ec, pc): continue
            cell = r[ec].strip(); sig = tw.get("id") == "tbl1" or r[pc].strip().endswith("b")   # tbl1 lists ONLY mutants with significant pEC50 shifts (per its caption)
            if cell.lower().startswith("no current"): eff, ratio = "LOF", None
            elif re.match(r"^[0-9.]+$", cell):
                ratio = float(cell) / wt
                eff = "LOF" if ratio >= 3 else "GOF" if ratio <= 1 / 3 else ("No net effect" if (0.67 <= ratio <= 1.5 and not sig) else None)
            else: continue
            rows.append(dict(species=sp, gene=GENE[m.group(1)], native_pos=int(m.group(3)), wt=m.group(2), mt=m.group(4), effect=eff,
                             label_basis="ec50_ratio(>=3 LOF,<=1/3 GOF,no current LOF; NNE 0.67-1.5 and not significant)" , fold_keq=ratio,
                             evidence=f"{pmc} {tw.get('id')}: " + " | ".join(r)[:200] + f" ; WT EC50 {wt}", technique=tech, pmid=pmid, doi=doi, year=year, source_table=tw.get("id")))
d = pd.DataFrame(rows).drop_duplicates(["pmid", "gene", "native_pos", "wt", "mt"], keep="first")
print(len(d), "parsed;", int(d.effect.notna().sum()), "labelled"); print(d.groupby("effect", dropna=False).size())
d[d.effect.notna()].to_csv(ROOT / "data/raw/new_literature/candidates_ec50.csv", index=False)
print(d[d.effect.notna()][["gene", "native_pos", "wt", "mt", "effect", "fold_keq"]].to_string())
