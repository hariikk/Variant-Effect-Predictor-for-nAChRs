"""Step 6: Sonnet usability check for the rows Haiku could not decide ("unclear", 136 rows after the Sonnet re-check of the flagged set).
Writes rows3/<pmid>.json (db fields only; Haiku's note is hidden) and batches3.json.
Run: python -X utf8 datacheck/verify_haiku/06_build_unclear.py"""
import json, glob
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
m = pd.read_csv(HERE / "haiku_row_status.csv"); s = pd.read_csv(HERE / "sonnet_recheck.csv")
rechecked = set(s.row_id)
todo = set(m[(m.status == "unclear") & ~m.row_id.isin(rechecked)].row_id)
meta = m.set_index("row_id")
pairs = {}
for f in sorted(glob.glob(str(HERE / "verdicts" / "*.json"))):
    pmid = Path(f).stem
    for v in json.loads(Path(f).read_text(encoding="utf-8")):
        rid = int(v["row_id"])
        if rid in todo and v.get("agree") == "unclear": pairs.setdefault(pmid, set()).add(rid)
(HERE / "rows3").mkdir(exist_ok=True); (HERE / "verdicts3").mkdir(exist_ok=True)
for pmid, ids in pairs.items():
    rows = []
    for rid in sorted(ids):
        r = meta.loc[rid]
        rows.append(dict(row_id=rid, species=r.species, subunit=r.subunit, mod=r.modification_type, wt=r.wildtype_aa,
                         reported_pos=None if pd.isna(r.original_position) else int(r.original_position), mapped_pos=None if pd.isna(r.position) else int(r.position),
                         mut=r.variant_aa, db_label=r.effect, technique=None if pd.isna(r.technique) else r.technique, pathology=None if pd.isna(r.pathology) else r.pathology))
    (HERE / "rows3" / f"{pmid}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
sizes = {p: (HERE / "packs" / f"{p}.txt").stat().st_size for p in pairs}
batches = []
for p in sorted(pairs, key=lambda p: -sizes[p]):
    for b in batches:
        if b["chars"] + sizes[p] <= 150_000: b["pmids"].append(p); b["chars"] += sizes[p]; b["rows"] += len(pairs[p]); break
    else: batches.append(dict(pmids=[p], chars=sizes[p], rows=len(pairs[p])))
for i, b in enumerate(batches): b["id"] = f"U{i+1:02d}"
(HERE / "batches3.json").write_text(json.dumps(batches, indent=1))
print(len(todo), "rows;", sum(len(v) for v in pairs.values()), "(row,paper) pairs;", len(pairs), "papers;", len(batches), "batches:", [(b["id"], b["rows"], b["chars"] // 1000) for b in batches])
print("rows without any unclear verdict pair:", len(todo - {r for v in pairs.values() for r in v}))
