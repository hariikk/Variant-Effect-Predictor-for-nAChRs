"""Download SUPPLEMENTARY FILES for every cached PMC paper that matters (training-table papers + scanned candidates with >=3 validated tokens) through Europe PMC's official REST
endpoint  https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/supplementaryFiles  (zip; OA articles only; the PMC website itself is behind a CAPTCHA and is NOT used).
Output: data_hunt/supp/<PMCID>/ + supp_index.csv (files per paper, token counts for xlsx/csv/docx/pdf text).   python -X utf8 data_hunt/fetch_supp.py"""
import sys, io, re, json, time, zipfile
from pathlib import Path
import pandas as pd, requests
HERE = Path(__file__).resolve().parent; REPO = HERE.parent; SUPP = HERE / "supp"; SUPP.mkdir(exist_ok=True)
H = {"User-Agent": "vep-nachr-hunt/0.1 (academic literature screening)"}
mp = json.loads((REPO / "datacheck/verify_v3/pmid_pmc_map.json").read_text())
ids = {v["pmcid"]: k for k, v in mp.items() if v.get("pmcid")}
scan = pd.read_csv(HERE / "scan_results.csv", dtype=str); scan["n"] = pd.to_numeric(scan.n_valid)
for r in scan[scan.n >= 3].itertuples(): ids.setdefault(r.pmcid if str(r.pmcid).startswith("PMC") else "PMC" + str(r.pmcid), r.pmid)
idx = pd.read_csv(HERE / "supp_index.csv", dtype=str) if (HERE / "supp_index.csv").exists() else pd.DataFrame(columns=["pmcid", "pmid", "status", "files"])
done = set(idx.pmcid); rows = []
print(len(ids), "papers;", len(done), "done", flush=True)
for n, (pc, pm) in enumerate(ids.items()):
    if pc in done: continue
    st, files = "", ""
    try:
        r = requests.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pc}/supplementaryFiles", headers=H, timeout=120)
        if r.status_code == 200 and r.content[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(r.content)); keep = [f for f in z.namelist() if not re.search(r"\.(gif|jpg|jpeg|png|tif|tiff|mp4|avi|mov)$", f, re.I)]
            for f in keep: z.extract(f, SUPP / pc)
            st, files = "ok", ";".join(keep)
        else: st = f"none(http {r.status_code})"
    except Exception as e: st = "error:" + str(e)[:50]
    rows.append(dict(pmcid=pc, pmid=pm, status=st, files=files))
    if len(rows) % 10 == 0 or n == len(ids) - 1:
        idx = pd.concat([idx, pd.DataFrame(rows)], ignore_index=True); idx.to_csv(HERE / "supp_index.csv", index=False); rows = []; print(f"[{n+1}/{len(ids)}]", flush=True)
    time.sleep(1.0)
if rows: pd.concat([idx, pd.DataFrame(rows)], ignore_index=True).to_csv(HERE / "supp_index.csv", index=False)
