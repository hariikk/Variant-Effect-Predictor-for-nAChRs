"""Step 4: build a BLIND Sonnet re-check of the 68 rows flagged by Haiku (contradicted / variant absent / renumbered).
Writes rows2/<pmid>.json (db fields only, Haiku verdict hidden) and batches2.json (papers grouped to <= BATCH_CHARS of paper text).
Run: python -X utf8 datacheck/verify_haiku/04_build_recheck.py"""
import json
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
BATCH_CHARS = 150_000
m = pd.read_csv(HERE / "haiku_row_status.csv")
rev = m[m.status.isin(["contradicted", "mixed_papers", "unverified_contradiction", "variant_absent"]) | (m.found == "renumbered")]
(HERE / "rows2").mkdir(exist_ok=True); (HERE / "verdicts2").mkdir(exist_ok=True)
papers = {}
for r in rev.itertuples():
    p = str(int(r.paper_pmid))
    papers.setdefault(p, []).append(dict(
        row_id=int(r.row_id), species=r.species, subunit=r.subunit, mod=r.modification_type, wt=r.wildtype_aa,
        reported_pos=None if pd.isna(r.original_position) else int(r.original_position),
        mapped_pos=None if pd.isna(r.position) else int(r.position), mut=r.variant_aa, db_label=r.effect,
        technique=None if pd.isna(r.technique) else r.technique, pathology=None if pd.isna(r.pathology) else r.pathology))
sizes = {p: (HERE / "packs" / f"{p}.txt").stat().st_size for p in papers}
batches = []
for p in sorted(papers, key=lambda p: -sizes[p]):
    for b in batches:
        if b["chars"] + sizes[p] <= BATCH_CHARS: b["pmids"].append(p); b["chars"] += sizes[p]; b["rows"] += len(papers[p]); break
    else: batches.append(dict(pmids=[p], chars=sizes[p], rows=len(papers[p])))
for i, b in enumerate(batches): b["id"] = f"S{i+1:02d}"
for p, rows in papers.items(): (HERE / "rows2" / f"{p}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
(HERE / "batches2.json").write_text(json.dumps(batches, indent=1))
print(len(rev), "rows,", len(papers), "papers,", len(batches), "batches:", [(b["id"], b["rows"], b["chars"] // 1000) for b in batches])
