"""Step 1 of the v3 audit: for every PMID cited in the training table, find a PMC id (idconv, no email sent) and fetch the OA full text (NCBI efetch, cached).
Output: datacheck/verify_v3/pmid_pmc_map.json  {pmid: {"pmcid": ..., "doi": ..., "text_chars": n}}
Run: python -I datacheck/verify_v3/01_fetch.py"""
import sys, json, re, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import requests
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "VEP Nachr2")); sys.path.insert(0, str(REPO / "VEP Nachr2" / "scripts"))
import vep_nachr2.data.loader as L
from _pmc import fetch_pmc_xml, XMLD
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx"))
pmids = sorted({t for v in df["pmid"] for t in L._pmid_tokens(v)})
print(len(pmids), "pmids")
out = {}
for i in range(0, len(pmids), 100):
    chunk = pmids[i:i + 100]
    r = requests.get("https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/", params={"ids": ",".join(chunk), "format": "json", "tool": "vep-nachr-datacheck"}, timeout=60)
    for rec in r.json().get("records", []):
        out[str(rec.get("pmid", rec["requested-id"]))] = {"pmcid": rec.get("pmcid"), "doi": rec.get("doi")}
    time.sleep(0.5)
for p in pmids: out.setdefault(p, {"pmcid": None, "doi": None})
n_ok = 0
for p, d in out.items():
    if d["pmcid"]:
        x = fetch_pmc_xml(d["pmcid"]); d["text_chars"] = len(x)
        n_ok += bool(x)
    else:
        d["text_chars"] = 0
(HERE / "pmid_pmc_map.json").write_text(json.dumps(out, indent=1))
print("with PMCID:", sum(1 for d in out.values() if d["pmcid"]), " with XML body:", n_ok, " without:", [p for p, d in out.items() if not d["text_chars"]][:80])
