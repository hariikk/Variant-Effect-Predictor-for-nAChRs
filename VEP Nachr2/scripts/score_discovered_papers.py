# -*- coding: utf-8 -*-
"""Fetch abstracts (PubMed efetch) for PubTator-discovered, not-yet-seen papers and rank them by how likely
they are to contain nAChR missense variants WITH functional readouts. Output: results/discovery/candidate_papers.xlsx
(clickable PMID/DOI). Run from "VEP Nachr2": python scripts/score_discovered_papers.py"""
import re, time, requests, pandas as pd
from xml.etree import ElementTree as ET
from openpyxl import load_workbook

u = pd.read_csv("results/discovery/pubtator_unique.csv", dtype={"pmid": str})
new = u[~u.seen].copy()
ab = {}
ids = new.pmid.tolist()
for i in range(0, len(ids), 150):
    for t in range(3):
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                             params={"db": "pubmed", "id": ",".join(ids[i:i + 150]), "retmode": "xml"}, timeout=90)
            if r.status_code == 200:
                for art in ET.fromstring(r.text).findall(".//PubmedArticle"):
                    pm = art.findtext(".//PMID")
                    text = " ".join("".join(x.itertext()) for x in art.findall(".//AbstractText"))
                    types = [x.text for x in art.findall(".//PublicationType")]
                    ab[pm] = (text, types)
                break
        except Exception:
            time.sleep(3)
    time.sleep(0.4)
SUB = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b|p\.\(?[A-Z][a-z]{2}\d+[A-Z][a-z]{2}")
FUNC = re.compile(r"oocyte|patch[- ]clamp|whole[- ]cell|two[- ]electrode|electrophysiolog|EC50|current|loss[- ]of[- ]function|gain[- ]of[- ]function|"
                  r"channel function|desensiti|gating|agonist|HEK|kinetic", re.I)
MUT = re.compile(r"mutation|mutant|variant|substitution|polymorphism|missense", re.I)
NACHR = re.compile(r"nicotinic|nAChR|acetylcholine receptor|CHRN", re.I)
rows = []
for r in new.itertuples():
    text, types = ab.get(r.pmid, ("", []))
    blob = f"{r.title} {text}"
    n_sub = len(set(SUB.findall(blob)))
    s = 0
    s += 3 if n_sub >= 1 else 0
    s += 2 if n_sub >= 3 else 0
    s += 2 if FUNC.search(blob) else 0
    s += 2 if MUT.search(blob) else 0
    s += 2 if NACHR.search(blob) else 0
    s -= 4 if any(t in ("Review", "Editorial", "Comment", "News") for t in types) else 0
    s += 1 if r.n_genes >= 2 and r.n_genes <= 6 else 0
    rows.append(dict(pmid=r.pmid, score=s, n_substitutions_in_abstract=n_sub, genes=r.genes, date=r.date, journal=r.journal,
                     title=r.title, doi=r.doi, pmcid=r.pmcid, has_abstract=bool(text), pub_types="; ".join(types[:3])))
out = pd.DataFrame(rows).sort_values(["score", "n_substitutions_in_abstract"], ascending=False)
out.to_csv("results/discovery/candidate_papers_scored.csv", index=False)
path = "results/discovery/candidate_papers.xlsx"
out.to_excel(path, index=False)
wb = load_workbook(path); ws = wb.active
hdr = {c.value: c.column for c in ws[1]}
for row in range(2, ws.max_row + 1):
    p = ws.cell(row, hdr["pmid"]); p.hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{p.value}/"; p.style = "Hyperlink"
    d = ws.cell(row, hdr["doi"])
    if d.value and str(d.value) != "nan":
        d.hyperlink = f"https://doi.org/{d.value}"; d.style = "Hyperlink"
wb.save(path)
print(len(out), "candidates; score>=9:", (out.score >= 9).sum(), "; score>=7:", (out.score >= 7).sum())
print(out.score.value_counts().sort_index(ascending=False).head(8).to_dict())
