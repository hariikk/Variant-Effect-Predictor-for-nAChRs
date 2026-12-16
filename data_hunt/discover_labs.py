"""Author-based discovery: classic nAChR mutagenesis labs -> PubMed PMIDs not in the ledger / candidates_pubmed.csv. Writes data_hunt/candidates_labs.csv.  python -I -X utf8 data_hunt/discover_labs.py"""
import requests, time, re
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
led = pd.read_csv(HERE / "papers_ledger.csv", dtype=str).fillna(""); seen = set(led.pmid[led.pmid != ""])
cand = set(pd.read_csv(HERE / "candidates_pubmed.csv", dtype=str).pmid)
LABS = ["Auerbach A", "Sine SM", "Engel AG", "Ohno K", "Bertrand D", "Bouzat C", "Lindstrom J", "Papke RL", "Lester HA", "Elgoyhen AB", "Millar NS", "Changeux JP", "Corringer PJ", "Cohen BN", "Dani JA", "Steinlein OK", "Bertrand S", "Lukas RJ", "Wang HL", "Shen XM", "Maelicke A", "Karlin A", "Akabas MH", "Jha A", "Nayak TK", "Purohit P", "Lee WY", "Mukhtasimova N", "Gotti C", "Moroni M", "Zwart R", "Sher E", "Picciotto MR", "Mihailescu S", "Tapia L", "Kuryatov A", "Champtiaux N", "Jensen AA", "Harpsøe K", "Hogg RC", "Hurst RS", "Eaton JB", "Fonck C", "Labarca C", "Yu R", "Hansen SB", "Taylor P", "Chang Y", "Gharpure A", "Noviello CM", "Hibbs RE", "Sivilotti LG", "Colquhoun D", "Beeson D", "Palace J", "Müller JS", "Abicht A", "Lochmüller H", "Shen XM"]
def get(path, params):
    for t in range(4):
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/" + path, params={**params, "tool": "vep-nachr-hunt"}, timeout=120)
            if r.status_code == 200: return r
        except Exception: pass
        time.sleep(3 * (t + 1))
NIC = '(nicotinic[tiab] OR nAChR*[tiab] OR "acetylcholine receptor"[tiab] OR AChR*[tiab] OR CHRN*[tiab])'
MUT = '(mutant*[tiab] OR mutation*[tiab] OR variant*[tiab] OR substitution*[tiab] OR mutagenesis[tiab] OR "knock-in"[tiab])'
hits = {}
for lab in LABS:
    r = get("esearch.fcgi", {"db": "pubmed", "term": f'"{lab}"[Author] AND {NIC} AND {MUT}', "retmax": 3000, "retmode": "json"})
    ids = r.json()["esearchresult"]["idlist"] if r else []
    new = [i for i in ids if i not in seen and i not in cand]
    for i in new: hits.setdefault(i, set()).add(lab)
    print(f"{lab:14s} {len(ids):4d} papers, {len(new):4d} unseen", flush=True); time.sleep(0.35)
ids = sorted(hits); rows = []
for i in range(0, len(ids), 200):
    r = get("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "xml"})
    if not r: continue
    for a in ET.fromstring(r.content).findall(".//PubmedArticle"):
        pmid = a.findtext(".//PMID"); t = a.find(".//ArticleTitle"); title = "".join(t.itertext()) if t is not None else ""
        ab = " ".join("".join(x.itertext()) for x in a.findall(".//AbstractText")); year = a.findtext(".//PubDate/Year") or (a.findtext(".//PubDate/MedlineDate") or "")[:4]
        doi = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "doi"), ""); pmc = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "pmc"), "")
        rows.append({"pmid": pmid, "pmcid": pmc, "doi": doi, "year": year, "title": title[:200], "labs": ";".join(sorted(hits[pmid])), "abstract": ab[:1500]})
    time.sleep(0.4)
out = pd.DataFrame(rows).sort_values("year", ascending=False); out.to_csv(HERE / "candidates_labs.csv", index=False)
print(len(out), "unseen lab papers;", (out.pmcid != "").sum(), "with PMCID")
