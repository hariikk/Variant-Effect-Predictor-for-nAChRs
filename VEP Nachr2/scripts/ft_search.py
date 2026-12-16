# -*- coding: utf-8 -*-
"""Europe PMC FULL-TEXT queries for nAChR mutant-table papers missed by title/abstract searches. -> results/discovery/wide/ft_pool.csv (pmcid not yet scanned)"""
import json, sys, time, requests, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
Q = ['("acetylcholine receptor" AND "gating equilibrium constant" AND mutant) AND OPEN_ACCESS:y',
     '("nicotinic receptor" AND "alanine scan" AND "EC50" AND oocytes) AND OPEN_ACCESS:y',
     '(nAChR AND "fold change" AND "EC50" AND ("point mutation" OR "mutant") AND ("two-electrode voltage clamp")) AND OPEN_ACCESS:y',
     '("congenital myasthenic" AND "single-channel" AND "mutant" AND "expressed in HEK") AND OPEN_ACCESS:y',
     '("nicotinic" AND ("loss of function" OR "gain of function") AND "EC50" AND "missense variant" AND oocytes) AND OPEN_ACCESS:y',
     '(CHRNA7 OR CHRNA4 OR CHRNB2 OR CHRNA3 OR CHRNB4 OR CHRNA1) AND ("EC50" OR "peak current") AND (variant OR mutation) AND OPEN_ACCESS:y']
pool = pd.read_csv("results/discovery/wide/oa_pool.csv", dtype=str); have = set(pool.pmcid)
rows = {}
for q in Q:
    cur = "*"; got = 0
    while got < 3000:
        for t in range(4):
            try: r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params={"query": q, "format": "json", "resultType": "lite", "pageSize": 1000, "cursorMark": cur}, timeout=180).json(); break
            except Exception: time.sleep(5); r = None
        if not r: break
        for x in r["resultList"]["result"]:
            if x.get("pmcid"): rows[x["pmcid"]] = dict(pmid=x.get("pmid"), pmcid=x["pmcid"], year=x.get("pubYear"), title=x.get("title", "")[:150])
        got += len(r["resultList"]["result"]); nxt = r.get("nextCursorMark")
        if not nxt or nxt == cur or got >= r.get("hitCount", 0): break
        cur = nxt
    print(q[:60], got, len(rows), flush=True)
new = [v for k, v in rows.items() if k not in have]; print("new pmcids", len(new))
pd.DataFrame(new).to_csv("results/discovery/wide/ft_pool.csv", index=False)
