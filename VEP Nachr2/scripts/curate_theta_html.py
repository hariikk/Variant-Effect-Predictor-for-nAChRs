# -*- coding: utf-8 -*-
"""Theta2 (gating equilibrium beta2/alpha2) ratio extraction from PMC HTML tables of papers whose efetch XML had no body. Same rule as curate_theta_tables.py.
Rule: Theta2(mut)/Theta2(WT) >= 3 GOF ; <= 1/3 LOF ; 0.67-1.5 NNE ; grey zones dropped. Numbering is checked later by the resolver (mature +signal peptide).
-> data/raw/new_literature/candidates_theta_html.csv      python scripts/curate_theta_html.py"""
import re, sys, html, json, pathlib, requests
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent
GENE = {"α": "CHRNA1", "β": "CHRNB1", "δ": "CHRND", "ε": "CHRNE", "ɛ": "CHRNE", "ϵ": "CHRNE", "γ": "CHRNG"}
TOK = re.compile(r"^([αβγδεɛϵ])\s?([A-Z])(\d{1,3})([A-Z])$")
def num(s):
    s = s.replace(",", "").replace("\u2212", "-"); m = re.match(r"^\s*([0-9.]+)", s); return float(m.group(1)) if m else None
SPECS = [("PMC2728446", "19279256", "Human", "Single-channel recording (BOSC23/HEK, human adult AChR)")]
rows = []
for pmc, pmid, sp, tech in SPECS:
    t = (ROOT / f"data/raw/literature/html/{pmc}.html").read_text(encoding="utf-8")
    r_ = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", params={"db": "pubmed", "id": pmid, "retmode": "json"}, timeout=60).json()["result"][pmid]
    doi = next((x["value"] for x in r_["articleids"] if x["idtype"] == "doi"), ""); year = int(r_["pubdate"][:4])
    for k, tb in enumerate(re.findall(r"<table.*?</table>", t, re.S)):
        trs = [[html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c))).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)] for tr in re.findall(r"<tr.*?</tr>", tb, re.S)]
        col = None
        for r in trs[:4]:
            for j, c in enumerate(r):
                if re.fullmatch(r"[Θθ]\s?2", c.strip()): col = j
        if col is None: continue
        wt = next((num(r[col]) for r in trs if r and re.match(r"^(wild[- ]?type|wt)", r[0].strip(), re.I) and len(r) > col and num(r[col])), None)
        if not wt: continue
        for r in trs:
            if not r or len(r) <= col: continue
            m = TOK.match(r[0].strip()); v = num(r[col])
            if not m or v is None: continue
            ratio = v / wt; lab = "GOF" if ratio >= 3 else "LOF" if ratio <= 1 / 3 else ("No net effect" if 0.67 <= ratio <= 1.5 else None)
            rows.append(dict(species=sp, gene=GENE[m.group(1)], native_pos=int(m.group(3)), wt=m.group(2), mt=m.group(4), effect=lab, label_basis="theta2_ratio(>=3 GOF,<=1/3 LOF,0.67-1.5 NNE)", fold_keq=ratio,
                             evidence=f"{pmc} table#{k}: " + " | ".join(r)[:200] + f" ; WT Theta2 {wt}", technique=tech, pmid=pmid, doi=doi, year=year, source_table=f"tbl{k}"))
d = pd.DataFrame(rows).drop_duplicates(["pmid", "gene", "native_pos", "wt", "mt"]); print(len(d), "parsed;", int(d.effect.notna().sum()), "labelled")
d[d.effect.notna()].to_csv(ROOT / "data/raw/new_literature/candidates_theta_html.csv", index=False)
print(d[["gene", "native_pos", "wt", "mt", "effect", "fold_keq"]].round(3).to_string())
