"""Builds data_hunt/papers_ledger.csv = every paper any session has already looked at, so a future hunt never re-reads it.
Sources merged (status precedence: in_training_table > rows_added > reviewed_* > scanned_oa_xml > worklist_seen):
  * PMIDs/DOIs cited by the v3 training table                    -> in_training_table
  * VEP Nachr2/data/raw/literature/xml|html (cached OA full text)  -> scanned_oa_xml  (PMID/DOI/title parsed from the file)
  * data_curation/datascraper_results/papers_seen.csv             -> worklist_seen / inaccessible
  * data_hunt/hunt_log.csv (appended by hunting scripts)          -> whatever status the hunt recorded
Run: python -I data_hunt/build_ledger.py"""
import re, sys, json, csv, glob, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "VEP Nachr2"))
import vep_nachr2.data.loader as L
rows = {}
def put(pmid, pmcid="", doi="", title="", status="", note="", src=""):
    pmid = str(pmid).strip() if pmid and str(pmid) != "nan" else ""
    pmcid = pmcid or ""; doi = (doi or "").lower().replace("https://doi.org/", "").strip()
    key = pmid or pmcid or doi
    if not key: return
    r = rows.setdefault(key, {"pmid": pmid, "pmcid": pmcid, "doi": doi, "title": "", "status": "", "sources": set(), "notes": ""})
    for k, v in (("pmid", pmid), ("pmcid", pmcid), ("doi", doi), ("title", title)):
        if v and not r[k]: r[k] = v
    rank = {"": 0, "worklist_seen": 1, "inaccessible_paywalled": 1, "scanned_oa_xml": 2, "reviewed_no_usable_rows": 3, "rows_added": 4, "in_training_table": 5}
    if rank.get(status, 3) >= rank.get(r["status"], 0): r["status"] = status or r["status"]
    if src: r["sources"].add(src)
    if note: r["notes"] = (r["notes"] + " | " + note).strip(" |")
# 1 training table
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx"))
for _, r in df.iterrows():
    for t in L._pmid_tokens(r.pmid): put(t, doi=str(r.doi).split(";")[0], status="in_training_table", src="v3_table")
# 2 cached OA xml
for f in glob.glob(str(REPO / "VEP Nachr2/data/raw/literature/xml/*.xml")):
    s = open(f, encoding="utf-8", errors="ignore").read(6000)
    pm = re.search(r'pub-id-type="pmid">(\d+)<', s); dm = re.search(r'pub-id-type="doi">([^<]+)<', s); tm = re.search(r"<article-title[^>]*>(.*?)</article-title>", s, re.S)
    put(pm.group(1) if pm else "", pmcid=Path(f).stem, doi=dm.group(1) if dm else "", title=re.sub(r"<[^>]+>", "", tm.group(1))[:160] if tm else "", status="scanned_oa_xml", src="oa_xml_cache")
for f in glob.glob(str(REPO / "VEP Nachr2/data/raw/literature/html/*.html")):
    put("", pmcid=Path(f).stem, status="scanned_oa_xml", src="oa_html_cache")
# 3 scraper ledger
ps = pd.read_csv(REPO / "data_curation/datascraper_results/papers_seen.csv")
for _, r in ps.iterrows():
    st = "inaccessible_paywalled" if "inaccessible" in str(r.statuses) else "worklist_seen"
    if bool(r.have_data): st = "in_training_table"
    put(r.pmid if pd.notna(r.pmid) else "", doi=str(r.doi) if pd.notna(r.doi) else "", title=str(r.title)[:160] if pd.notna(r.title) else "", status=st, src="papers_seen")
# 4 hunt log
hl = HERE / "hunt_log.csv"
if hl.exists():
    for r in pd.read_csv(hl, dtype=str).fillna("").to_dict("records"):
        put(r["pmid"], pmcid=r.get("pmcid", ""), doi=r.get("doi", ""), title=r.get("title", ""), status=r["status"], note=r.get("notes", ""), src="hunt_" + r.get("date", ""))
out = pd.DataFrame([{**r, "sources": ";".join(sorted(r["sources"]))} for r in rows.values()]).sort_values(["status", "pmid"])
out.to_csv(HERE / "papers_ledger.csv", index=False)
print(len(out), "papers"); print(out.status.value_counts())
