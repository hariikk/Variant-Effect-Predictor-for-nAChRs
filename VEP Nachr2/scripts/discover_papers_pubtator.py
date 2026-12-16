"""Find CHRN functional-variant papers via PubTator 3 (NCBI) that are NOT yet in our screened set.

Output: results/discovery/pubtator_hits.csv (every hit) and candidate_papers.xlsx (new, ranked,
clickable PMID/DOI links). Public NCBI APIs only; no user data is sent.
Run from "VEP Nachr2":  python scripts/discover_papers_pubtator.py
"""
import json, os, re, sys, time
import pandas as pd, requests

OUT = "results/discovery"
os.makedirs(OUT, exist_ok=True)
GENES = {"CHRNA1": 1134, "CHRNA2": 1135, "CHRNA3": 1136, "CHRNA4": 1137, "CHRNA5": 1138, "CHRNA6": 8973,
         "CHRNA7": 1139, "CHRNA9": 55584, "CHRNA10": 57053, "CHRNB1": 1140, "CHRNB2": 1141,
         "CHRNB3": 1142, "CHRNB4": 1143, "CHRND": 1144, "CHRNE": 1145, "CHRNG": 1146}
FUNC = '(oocyte OR oocytes OR "patch clamp" OR "patch-clamp" OR "whole-cell" OR "two-electrode" OR electrophysiology OR "loss of function" OR "gain of function" OR "loss-of-function" OR "gain-of-function" OR EC50)'
B = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search/"
S = requests.Session()
S.headers["User-Agent"] = "nachr-literature-discovery/0.1"

def get(params, tries=4):
    for t in range(tries):
        try:
            r = S.get(B, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(2 * (t + 1))
    return None

hit_file = f"{OUT}/pubtator_hits.csv"
rows = pd.read_csv(hit_file).to_dict("records") if os.path.exists(hit_file) else []
done = {(r["gene"], r["page"]) for r in rows if "page" in r}
for g, gid in GENES.items():
    q = f"@GENE_{g} AND @VARIANT AND {FUNC}"
    first = get({"text": q, "page": 1})
    if not first:
        print(g, "failed"); continue
    n_pages = first["total_pages"]
    print(g, first["count"], "hits,", n_pages, "pages", flush=True)
    for p in range(1, n_pages + 1):
        if (g, p) in done:
            continue
        d = first if p == 1 else get({"text": q, "page": p})
        if not d:
            continue
        for x in d["results"]:
            rows.append({"gene": g, "page": p, "pmid": x.get("pmid"), "pmcid": x.get("pmcid"),
                         "title": x.get("title"), "journal": x.get("journal"),
                         "date": (x.get("date") or "")[:10], "doi": x.get("doi"),
                         "score": x.get("score")})
        time.sleep(0.35)
    pd.DataFrame(rows).to_csv(hit_file, index=False)
print("total rows", len(rows))
