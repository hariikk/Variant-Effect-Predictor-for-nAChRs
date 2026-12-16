"""Europe PMC FULL-TEXT search (open access) -> PMC ids not in ledger / earlier candidate files -> data_hunt/candidates_epmc.csv (columns like candidates_pubmed.csv; abstract from the search 'lite' record is not
available, so abstract is fetched from PubMed by efetch).   python -I -X utf8 data_hunt/discover_epmc.py"""
import requests, time, re, urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
seen_pmid, seen_pmc = set(), set()
for f in ("papers_ledger.csv", "candidates_pubmed.csv", "candidates_pubmed2.csv", "candidates_citations.csv"):
    d = pd.read_csv(HERE / f, dtype=str).fillna("")
    seen_pmid |= set(d.pmid[d.pmid != ""]);
    if "pmcid" in d: seen_pmc |= set(d.pmcid[d.pmcid != ""])
NIC = '("nicotinic" OR "nAChR" OR "nAChRs" OR "CHRNA4" OR "CHRNA7" OR "CHRNB2" OR "CHRNA1" OR "CHRNE" OR "CHRNA3" OR "CHRNB4" OR "CHRNA6" OR "CHRNA9" OR "CHRND" OR "CHRNG" OR "acetylcholine receptor")'
Q = {
 "ec50_mut": f'{NIC} AND "EC50" AND ("mutant" OR "mutation" OR "substitution") AND ("oocytes" OR "HEK" OR "patch-clamp" OR "voltage-clamp")',
 "gof_lof": f'{NIC} AND ("gain-of-function" OR "gain of function" OR "loss-of-function" OR "loss of function") AND ("variant" OR "mutation") AND ("current" OR "EC50" OR "oocyte")',
 "cms": f'{NIC} AND ("slow-channel" OR "fast-channel" OR "congenital myasthenic") AND ("mutation" OR "variant") AND ("single-channel" OR "EC50" OR "kinetic")',
 "epilepsy": f'("CHRNA4" OR "CHRNB2" OR "CHRNA2") AND ("epilepsy" OR "ADNFLE" OR "SHE") AND ("functional" OR "electrophysiolog" OR "oocyte")',
 "alanine": f'{NIC} AND ("alanine scan" OR "alanine-scanning" OR "tryptophan scan" OR "cysteine scan" OR "alanine substitution" OR "site-directed mutagenesis") AND "EC50"',
 "gating": f'{NIC} AND ("open probability" OR "gating" OR "desensitization") AND ("mutant" OR "mutation") AND ("single-channel" OR "EC50" OR "current")',
}
def search(q, cap=4000):
    out, cur = [], "*"
    while len(out) < cap:
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({"query": f"({q}) AND OPEN_ACCESS:y", "format": "json", "pageSize": 1000, "resultType": "lite", "cursorMark": cur})
        r = None
        for t in range(4):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 200: break
            except Exception: pass
            time.sleep(4 * (t + 1))
        if r is None or r.status_code != 200: break
        js = r.json(); res = js.get("resultList", {}).get("result", [])
        out += res
        nxt = js.get("nextCursorMark")
        if not res or not nxt or nxt == cur: break
        cur = nxt; time.sleep(0.5)
    return out
found = {}
for name, q in Q.items():
    res = search(q); print(f"{name:10s} {len(res)} hits", flush=True)
    for x in res:
        k = x.get("pmid") or x.get("id"); found.setdefault(k, {"pmid": x.get("pmid", ""), "pmcid": x.get("pmcid", ""), "doi": x.get("doi", ""), "year": x.get("pubYear", ""), "title": x.get("title", ""), "queries": set()})["queries"].add(name)
new = {k: v for k, v in found.items() if v["pmid"] not in seen_pmid and v["pmcid"] not in seen_pmc}
print(len(found), "total;", len(new), "unseen", flush=True)
rows = [{**v, "queries": ";".join(sorted(v["queries"])), "n_variant_tokens": 0, "variants": "", "score": 0, "abstract": ""} for v in new.values()]
pd.DataFrame(rows).to_csv(HERE / "candidates_epmc.csv", index=False)
print("saved", len(rows))
