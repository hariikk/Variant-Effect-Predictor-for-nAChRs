# -*- coding: utf-8 -*-
"""Assemble data/raw/new_literature/new_rows_verified_v5.csv from all curated sources (gating-table candidates + manual rows).
Rows listed in data/raw/new_literature/exclusions.csv (species,gene,native_pos,wt,mt,reason) are kept but include=False.
python scripts/assemble_new_rows_v5.py   (v5 variant: same inputs + pending_hunt_*.csv, writes new_rows_verified_v5.csv so the plus/plus3 rebuilds stay reproducible)"""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "data/raw/new_literature"
parts = []
for f in ["candidates_gating.csv", "manual_rows.csv"] + sorted(p.name for p in D.glob("candidates_*.csv") if p.name != "candidates_gating.csv") + sorted(p.name for p in D.glob("pending_hunt_*.csv") if p.stem[-1] in "bcd"):
    if (D / f).exists(): parts.append(pd.read_csv(D / f, dtype={"pmid": str}).assign(source_file=f))
d = pd.concat(parts, ignore_index=True)
d["key"] = d.species.str.lower() + "|" + d.gene + "|" + d.wt + d.native_pos.astype(int).astype(str) + d.mt
d = d.drop_duplicates("key", keep="first")
ex = pd.read_csv(D / "exclusions.csv", dtype=str) if (D / "exclusions.csv").exists() else pd.DataFrame(columns=["species", "gene", "native_pos", "wt", "mt", "reason"])
exk = {r.species.lower() + "|" + r.gene + "|" + r.wt + str(int(r.native_pos)) + r.mt: r.reason for r in ex.itertuples()}
# numbering overrides: rows whose reported (mature) position also happens to match the precursor frame -> make the frame explicit (mouse alpha1 signal peptide = 20 aa)
ov = pd.read_csv(D / "numbering_overrides.csv", dtype=str) if (D / "numbering_overrides.csv").exists() else pd.DataFrame(columns=["species", "gene", "native_pos", "wt", "override_pos"])
ovk = {(r.species.lower(), r.gene, r.wt, int(r.native_pos)): int(r.override_pos) for r in ov.itertuples()}
d["reported_pos"] = d.native_pos
d["native_pos"] = [ovk.get((s_.lower(), g_, w_, int(p_)), int(p_)) for s_, g_, w_, p_ in zip(d.species, d.gene, d.wt, d.native_pos)]
d["exclusion_reason"] = d.key.map(exk); d["include"] = d.exclusion_reason.isna() & d.effect.notna()
if "pathology" not in d: d["pathology"] = ""
d.to_csv(D / "new_rows_verified_v5.csv", index=False)
print(len(d), "rows;", int(d.include.sum()), "included"); print(d[d.include].groupby(["species", "gene", "effect"]).size().unstack(fill_value=0))
