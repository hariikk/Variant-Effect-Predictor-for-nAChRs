"""Citation chasing: PubMed elink (cited-in + related) from every paper already contributing rows (ledger status in_training_table / rows_added / reviewed_*) -> unseen PMIDs
-> abstracts -> nAChR filter -> data_hunt/candidates_citations.csv (same columns as candidates_pubmed.csv).   python -I -X utf8 data_hunt/discover_citations.py"""
import requests, time, re
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
led = pd.read_csv(HERE / "papers_ledger.csv", dtype=str).fillna("")
seen = set(led.pmid[led.pmid != ""])
for f in ("candidates_pubmed.csv", "candidates_pubmed2.csv"):
    if (HERE / f).exists(): seen |= set(pd.read_csv(HERE / f, dtype=str).pmid)
seeds = [p for p in led.pmid[led.status.isin(["in_training_table", "rows_added", "reviewed_corroboration"]) & (led.pmid != "")]]
print(len(seeds), "seed papers", flush=True)
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(path, params, tries=4):
    for t in range(tries):
        try:
            r = requests.get(EU + path, params={**params, "tool": "vep-nachr-hunt"}, timeout=120)
            if r.status_code == 200: return r
        except Exception: pass
        time.sleep(3 * (t + 1))
    return None
found = {}
for link in ("pubmed_pubmed_citedin", "pubmed_pubmed"):
    for i in range(0, len(seeds), 40):
        b = seeds[i:i + 40]
        r = get("elink.fcgi", {"dbfrom": "pubmed", "db": "pubmed", "linkname": link, "retmode": "json", **{"id": b}})
        if r is None: continue
        try: js = r.json()
        except Exception: continue
        for ls in js.get("linksets", []):
            src = ls.get("ids", [""])[0]
            for ld in ls.get("linksetdbs", []):
                for pid in ld.get("links", []): found.setdefault(str(pid), set()).add(f"{link}:{src}")
        time.sleep(0.4)
    print(link, "cumulative", len(found), flush=True)
new = sorted(p for p in found if p not in seen); print("unseen", len(new), flush=True)
VAR = re.compile(r"(?<![A-Za-z])[ARNDCQEGHILKMFPSTWYV]\d{1,4}[ARNDCQEGHILKMFPSTWYV*](?![a-z0-9])|\b(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\d{1,4}(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\b")
NIC = re.compile(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*|myasthen", re.I)
rows = []
for i in range(0, len(new), 200):
    r = get("efetch.fcgi", {"db": "pubmed", "id": ",".join(new[i:i + 200]), "retmode": "xml"})
    if r is None: continue
    for a in ET.fromstring(r.content).findall(".//PubmedArticle"):
        pmid = a.findtext(".//PMID"); title = "".join(a.find(".//ArticleTitle").itertext()) if a.find(".//ArticleTitle") is not None else ""
        abs_ = " ".join("".join(x.itertext()) for x in a.findall(".//AbstractText")); year = a.findtext(".//PubDate/Year") or (a.findtext(".//PubDate/MedlineDate") or "")[:4]
        txt = title + " " + abs_
        if not NIC.search(txt): continue
        doi = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "doi"), ""); pmc = next((x.text for x in a.findall(".//ArticleId") if x.get("IdType") == "pmc"), "")
        nv = len(set(VAR.findall(txt))); f = lambda *k: sum(1 for w in k if re.search(w, txt, re.I))
        score = 3 * min(nv, 5) + 2 * f("EC50", "gating", "desensiti", "single-channel", "open probability", "gain.of.function", "loss.of.function", "slow-channel", "fast-channel") + f("oocyte", "patch", "voltage.clamp", "HEK") - 4 * f("review", "meta-analysis") + 2 * f("nicotinic", "nAChR", "AChR")
        rows.append({"pmid": pmid, "pmcid": pmc, "doi": doi, "year": year, "title": title[:200], "n_variant_tokens": nv, "variants": ";".join(sorted(set(VAR.findall(txt)))[:12]), "score": score,
                     "queries": "citation", "abstract": abs_[:1500]})
    print(f"efetch {min(i + 200, len(new))}/{len(new)}", flush=True); time.sleep(0.4)
out = pd.DataFrame(rows).sort_values("score", ascending=False); out.to_csv(HERE / "candidates_citations.csv", index=False)
print(len(out), "nAChR candidates;", (out.n_variant_tokens > 0).sum(), "with variant tokens;", (out.pmcid != "").sum(), "with PMCID")
