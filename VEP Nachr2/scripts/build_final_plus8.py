# -*- coding: utf-8 -*-
"""Build the cleaned training tables from plus7 (= plus5 + 12 label corrections):
  plus7r = plus7 + 15 relabels      (data/raw/plus8/relabel_rows.csv)   -> label-only change, same rows as plus5
  plus7d = plus7 - 91 dropped rows  (data/raw/plus8/drop_rows.csv)      -> rows removed, labels as plus7
  plus8  = plus7 - 91 dropped + 15 relabels                              -> the cleaned table
Rows are matched on species|subunit|wt|mapped position|mut (unique per deduplicated row); every key must hit >=1 raw row, relabels exactly 1 with the expected old label.
python -X utf8 scripts/build_final_plus8.py"""
import sys, shutil
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; RAW = ROOT / "data/raw"
base = pd.read_excel(RAW / "plus7/final_mapped.xlsx", sheet_name="unique_variants")
key = lambda d: d["Species"].astype(str).str.lower() + "|" + d["nAChR subunit"] + "|" + d["Initial AA"] + "|" + pd.to_numeric(d["AA position"], errors="coerce").astype("Int64").astype(str) + "|" + d["New AA"]
base["_k"] = key(base)
kk = lambda r: f"{r.species}|{r.subunit}|{r.wt}|{r.mapped_pos}|{r.mut}"
drop = pd.read_csv(RAW / "plus8/drop_rows.csv"); rel = pd.read_csv(RAW / "plus8/relabel_rows.csv")
dkeys = {kk(r) for r in drop.itertuples()}
for k in dkeys: assert (base._k == k).any(), f"drop key not found: {k}"
def apply_rel(df):
    df = df.copy()
    for r in rel.itertuples():
        h = df.index[df._k == kk(r)]; assert len(h) == 1, (kk(r), len(h)); assert df.at[h[0], "Effect"] == r.old_label, (kk(r), df.at[h[0], "Effect"])
        df.at[h[0], "Effect"] = r.new_label; df.at[h[0], "Correct?"] = "Label corrected 2026-12-16 (plus8, Sonnet+Haiku)"
    return df
variants = {"plus7r": apply_rel(base), "plus7d": base[~base._k.isin(dkeys)].copy(), "plus8": apply_rel(base[~base._k.isin(dkeys)].copy())}
for name, d in variants.items():
    out = RAW / name; out.mkdir(exist_ok=True)
    with pd.ExcelWriter(out / "final_mapped.xlsx") as w: d.drop(columns="_k").to_excel(w, sheet_name="unique_variants", index=False)
    shutil.copy(RAW / "plus5/numbering_resolutions.csv", out / "numbering_resolutions.csv")
    print(name, len(d), "raw rows ->", out / "final_mapped.xlsx")
