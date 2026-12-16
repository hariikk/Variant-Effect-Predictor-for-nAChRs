# -*- coding: utf-8 -*-
"""Print PubMed title/abstract/DOI/PMC for PMIDs via NCBI efetch.   python scripts/lit_abs.py PMID ..."""
import sys, re, html, requests
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
ids = sys.argv[1:]
r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}, timeout=90)
for art in ET.fromstring(r.text).findall(".//PubmedArticle"):
    pm = art.findtext(".//PMID"); t = "".join(art.find(".//ArticleTitle").itertext())
    ab = " ".join("".join(x.itertext()) for x in art.findall(".//AbstractText"))
    doi = next((x.text for x in art.findall(".//ArticleId") if x.get("IdType") == "doi"), ""); pmc = next((x.text for x in art.findall(".//ArticleId") if x.get("IdType") == "pmc"), "")
    print(f"\n##### {pm} | {t}\nDOI {doi} | {pmc} | {art.findtext('.//Journal/Title')} {art.findtext('.//PubDate/Year')}\n{ab}")
