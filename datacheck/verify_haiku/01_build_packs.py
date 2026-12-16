"""Step 1 of the Haiku double-check: for every open-access paper cited by the final training table (plus5, 950 rows),
write  packs/<pmid>.txt  (title + abstract + body/tables/captions, references stripped)  and  rows/<pmid>.json  (rows to verify),
then group papers into batches (<= BATCH_CHARS of paper text each) -> batches.json.  Paywalled / no-full-text papers are skipped and listed in skipped.csv.
Run: python -X utf8 datacheck/verify_haiku/01_build_packs.py"""
import sys, json, re, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import requests, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/"VEP Nachr2")); sys.path.insert(0, str(REPO/"VEP Nachr2/scripts")); sys.path.insert(0, str(REPO/"datacheck/verify_v3"))
import vlib, vep_nachr2.data.loader as L
from _pmc import fetch_pmc_xml
BATCH_CHARS = 210_000
REF_RX = re.compile(r"PubMed|Google Scholar|CrossRef|PMC free article|\[Ref list\]", re.I)

df = pd.read_csv(REPO/"VEP Nachr2/results/plus5_rows.csv"); df["row_id"] = range(len(df))
df["toks"] = df.pmid.astype(str).map(L._pmid_tokens)
mpf = REPO/"datacheck/verify_v3/pmid_pmc_map.json"; mp = json.loads(mpf.read_text())
allp = sorted({t for ts in df.toks for t in ts})
new = [p for p in allp if p not in mp]
if new:
    r = requests.get("https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/", params={"ids": ",".join(new), "format": "json", "tool": "vep-nachr-datacheck"}, timeout=60)
    for rec in r.json().get("records", []): mp[str(rec.get("pmid", rec["requested-id"]))] = {"pmcid": rec.get("pmcid"), "doi": rec.get("doi")}
    for p in new:
        mp.setdefault(p, {"pmcid": None, "doi": None})
        if mp[p].get("pmcid"): mp[p]["text_chars"] = len(fetch_pmc_xml(mp[p]["pmcid"]))
    mpf.write_text(json.dumps(mp, indent=1))

(HERE/"packs").mkdir(exist_ok=True); (HERE/"rows").mkdir(exist_ok=True)
papers, skipped = {}, []
for p in allp:
    pm = mp.get(p, {}).get("pmcid"); nrows = int(sum(p in ts for ts in df.toks))
    if not pm: skipped.append((p, nrows, "no PMCID (paywalled / not OA)")); continue
    title, abs_, ch, src = vlib.load_chunks(pm)
    ch = [c for c in ch if not REF_RX.search(c)]
    body = "\n".join(ch)
    if len(body) < 3000: skipped.append((p, nrows, f"PMC text too short ({len(body)} chars, src={src})")); continue
    txt = f"PMID {p} | {pm} | source={src}\nTITLE: {title}\nABSTRACT: {abs_}\n\nFULL TEXT (tables as 'cell | cell'):\n{body}\n"
    (HERE/"packs"/f"{p}.txt").write_text(txt, encoding="utf-8")
    sub = df[df.toks.map(lambda ts: p in ts)]
    rows = [dict(row_id=int(r.row_id), species=r.species, subunit=r.subunit, mod=r.modification_type, wt=r.wildtype_aa, reported_pos=(None if pd.isna(r.original_position) else r.original_position), mapped_pos=int(r.position) if not pd.isna(r.position) else None,
                 mut=r.variant_aa, db_label=r.effect, technique=r.technique, pathology=(None if pd.isna(r.pathology) else r.pathology), all_pmids=r.pmid) for r in sub.itertuples()]
    (HERE/"rows"/f"{p}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    papers[p] = dict(chars=len(txt), n_rows=len(rows), src=src)
pd.DataFrame(skipped, columns=["pmid", "n_rows", "reason"]).to_csv(HERE/"skipped.csv", index=False)

# batches: largest-first bin packing by chars
order = sorted(papers, key=lambda p: -papers[p]["chars"]); batches = []
for p in order:
    for b in batches:
        if b["chars"] + papers[p]["chars"] <= BATCH_CHARS: b["pmids"].append(p); b["chars"] += papers[p]["chars"]; b["rows"] += papers[p]["n_rows"]; break
    else: batches.append(dict(pmids=[p], chars=papers[p]["chars"], rows=papers[p]["n_rows"]))
for i, b in enumerate(batches): b["id"] = f"B{i+1:02d}"
(HERE/"batches.json").write_text(json.dumps(batches, indent=1))
print(f"{len(papers)} papers with text, {sum(v['n_rows'] for v in papers.values())} (row,paper) pairs, {df[df.toks.map(lambda ts: any(t in papers for t in ts))].shape[0]} distinct rows covered of {len(df)}")
print(f"{len(skipped)} papers skipped ({sum(s[1] for s in skipped)} row-citations); {len(batches)} batches, chars/batch:", [b['chars']//1000 for b in batches])
