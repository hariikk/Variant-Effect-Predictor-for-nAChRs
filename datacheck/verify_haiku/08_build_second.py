"""Step 8: Haiku second check of the 15 relabel suggestions made by Sonnet (usable_relabel). Writes rows4/<pmid>.json (db fields + Sonnet's proposed label + evidence) and batches4.json.
Run: python -X utf8 datacheck/verify_haiku/08_build_second.py"""
import json
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
r = pd.read_csv(HERE / "sonnet_unclear_rows.csv"); r = r[r.outcome == "usable_relabel"]
(HERE / "rows4").mkdir(exist_ok=True); (HERE / "verdicts4").mkdir(exist_ok=True)
by = {}
for x in r.itertuples():
    by.setdefault(str(int(x.pmid)), []).append(dict(row_id=int(x.row_id), species=x.species, subunit=x.subunit, wt=x.wildtype_aa,
        reported_pos=None if pd.isna(x.original_position) else int(x.original_position), mapped_pos=int(x.position), mut=x.variant_aa, db_label=x.effect,
        proposed_label=x.suggested_label, claimed_numbers=None if pd.isna(x.numbers) else x.numbers, claimed_quote=None if pd.isna(x.quote) else x.quote))
for p, rows in by.items(): (HERE / "rows4" / f"{p}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
sizes = {p: (HERE / "packs" / f"{p}.txt").stat().st_size for p in by}; batches = []
for p in sorted(by, key=lambda p: -sizes[p]):
    for b in batches:
        if b["chars"] + sizes[p] <= 150_000: b["pmids"].append(p); b["chars"] += sizes[p]; b["rows"] += len(by[p]); break
    else: batches.append(dict(pmids=[p], chars=sizes[p], rows=len(by[p])))
for i, b in enumerate(batches): b["id"] = f"H{i+1:02d}"
(HERE / "batches4.json").write_text(json.dumps(batches, indent=1)); print(len(r), "rows", len(by), "papers", [(b["id"], b["rows"], b["chars"] // 1000) for b in batches])
