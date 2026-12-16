"""Discovery v3 (broader synonyms; excludes ledger + candidates_pubmed): PubMed title/abstract queries -> PMIDs not in data_hunt/papers_ledger.csv -> abstracts (efetch) -> score -> data_hunt/candidates_pubmed.csv
python -I data_hunt/discover_pubmed.py"""
import requests, time, re, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
led = pd.read_csv(HERE / "papers_ledger.csv", dtype=str).fillna("")
seen = set(led.pmid[led.pmid != ""]) | set(pd.read_csv(HERE / "candidates_pubmed.csv", dtype=str).pmid)
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(path, params, tries=4):
    params = {**params, "tool": "vep-nachr-hunt"}
    for t in range(tries):
        try:
            r = requests.get(EU + path, params=params, timeout=120)
            if r.status_code == 200: return r
        except Exception: pass
        time.sleep(3 * (t + 1))
    return None
NIC = '(nicotinic[tiab] OR nAChR*[tiab] OR "acetylcholine receptor*"[tiab] OR AChR*[tiab] OR CHRNA*[tiab] OR CHRNB*[tiab] OR CHRND[tiab] OR CHRNE[tiab] OR CHRNG[tiab] OR alpha7[tiab] OR α7[tiab] OR α4β2[tiab] OR α3β4[tiab] OR α9α10[tiab] OR alpha9[tiab] OR alpha3beta4[tiab] OR alpha6[tiab] OR "muscle-type receptor*"[tiab] OR "end-plate"[tiab] OR endplate[tiab] OR "Cys-loop"[tiab] OR "pentameric ligand-gated"[tiab] OR "slow-channel"[tiab] OR "fast-channel"[tiab])'
MUT = '(mutant*[tiab] OR mutation*[tiab] OR variant*[tiab] OR substitution*[tiab] OR "site-directed"[tiab] OR mutagenesis[tiab] OR "alanine scan*"[tiab] OR "tryptophan scan*"[tiab] OR "cysteine scan*"[tiab] OR chimera*[tiab] OR "point mutation*"[tiab] OR knock-in[tiab] OR knockin[tiab] OR "pathogenic"[tiab] OR "de novo"[tiab] OR polymorphism*[tiab] OR residue*[tiab])'
queries = {"gen2": f"{NIC} AND {MUT}", "func2": f"{NIC} AND {MUT} AND (EC50[tiab] OR gating[tiab] OR desensiti*[tiab] OR \"single-channel\"[tiab] OR \"gain-of-function\"[tiab] OR \"loss-of-function\"[tiab] OR electrophysiolog*[tiab] OR \"patch-clamp\"[tiab] OR \"voltage-clamp\"[tiab] OR oocyte*[tiab] OR \"two-electrode\"[tiab] OR \"concentration-response\"[tiab] OR \"dose-response\"[tiab])",
           "recent": f"{NIC} AND {MUT} AND 2025:2027[dp]", "clin2": f"({NIC}) AND (myasthen*[tiab] OR epilep*[tiab] OR seizure*[tiab] OR schizophreni*[tiab] OR autism[tiab] OR deafness[tiab] OR pterygium[tiab] OR dysautonomia[tiab] OR \"bladder\"[tiab] OR \"Alzheimer\"[tiab] OR \"nicotine\"[tiab] OR \"smoking\"[tiab] OR \"neurodevelopment*\"[tiab]) AND (variant*[tiab] OR mutation*[tiab])"}
pm = {}
for n, q in queries.items():
    r = get("esearch.fcgi", {"db": "pubmed", "term": q, "retmax": 20000, "retmode": "json"}); ids = r.json()["esearchresult"]["idlist"]
    for i in ids: pm.setdefault(i, set()).add(n)
    print(f"{n:10s} {len(ids):5d} hits", flush=True); time.sleep(0.4)
new = sorted(i for i in pm if i not in seen); print("total", len(pm), "new vs ledger", len(new), flush=True)
VAR = re.compile(r"(?<![A-Za-z])[ARNDCQEGHILKMFPSTWYV]\d{1,4}[ARNDCQEGHILKMFPSTWYV*](?![a-z0-9])|\b(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\d{1,4}(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\b")
rows = []
for i in range(0, len(new), 200):
    r = get("efetch.fcgi", {"db": "pubmed", "id": ",".join(new[i:i + 200]), "retmode": "xml"})
    if r is None: continue
    root = ET.fromstring(r.content)
    for a in root.findall(".//PubmedArticle"):
        pmid = a.findtext(".//PMID"); title = "".join(a.find(".//ArticleTitle").itertext()) if a.find(".//ArticleTitle") is not None else ""
        abs_ = " ".join("".join(x.itertext()) for x in a.findall(".//AbstractText")); year = a.findtext(".//PubDate/Year") or (a.findtext(".//PubDate/MedlineDate") or "")[:4]
        doi = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "doi"), ""); pmc = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "pmc"), "")
        txt = title + " " + abs_; nv = len(set(VAR.findall(txt)))
        f = lambda *k: sum(1 for w in k if re.search(w, txt, re.I))
        score = 3 * min(nv, 5) + 2 * f("EC50", "gating", "desensiti", "single-channel", "open probability", "gain.of.function", "loss.of.function", "slow-channel", "fast-channel", "hypersensitiv") + f("oocyte", "patch", "voltage.clamp", "HEK") - 4 * f("review", "meta-analysis") + 2 * f("nicotinic", "nAChR", "AChR")
        rows.append({"pmid": pmid, "pmcid": pmc, "doi": doi, "year": year, "title": title[:200], "n_variant_tokens": nv, "variants": ";".join(sorted(set(VAR.findall(txt)))[:12]), "score": score, "queries": ";".join(sorted(pm[pmid])), "abstract": abs_[:1500]})
    print(f"efetch {min(i+200, len(new))}/{len(new)}", flush=True); time.sleep(0.4)
out = pd.DataFrame(rows).sort_values("score", ascending=False); out.to_csv(HERE / "candidates_pubmed2.csv", index=False)
print(len(out), "candidates;", (out.n_variant_tokens > 0).sum(), "with variant tokens in title/abstract;", (out.pmcid != "").sum(), "with PMCID")
