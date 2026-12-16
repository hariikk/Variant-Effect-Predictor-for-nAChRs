# -*- coding: utf-8 -*-
"""Build the v7 training table = plus5 + label corrections (Haiku + blind Sonnet agreed the stored label was wrong).
  python scripts/build_final_plus7.py [--include-threshold]
Reads data/raw/plus5/final_mapped.xlsx and data/raw/plus7/label_corrections.csv (one raw row per correction, matched on species|subunit|wt|mapped position|mut and old label; any mismatch aborts).
--include-threshold also applies data/raw/plus7/label_corrections_threshold.csv (13 Ala-scan rows whose small p<0.001 EC50 shifts, 1.3-1.5 fold, the models read as GOF/LOF; NOT applied by default).
Writes data/raw/plus7/final_mapped.xlsx (+ numbering_resolutions.csv copy). plus5 is left untouched."""
import sys, shutil
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; P5 = ROOT / "data/raw/plus5"; P7 = ROOT / "data/raw/plus7"
raw = pd.read_excel(P5 / "final_mapped.xlsx", sheet_name="unique_variants")
key = lambda d: d["Species"].astype(str).str.lower() + "|" + d["nAChR subunit"] + "|" + d["Initial AA"] + "|" + pd.to_numeric(d["AA position"], errors="coerce").astype("Int64").astype(str) + "|" + d["New AA"]
raw["_k"] = key(raw)
files = ["label_corrections.csv"] + (["label_corrections_threshold.csv"] if "--include-threshold" in sys.argv else [])
fix = pd.concat([pd.read_csv(P7 / f) for f in files], ignore_index=True)
for r in fix.itertuples():
    k = f"{r.species}|{r.subunit}|{r.wt}|{r.mapped_pos}|{r.mut}"
    hit = raw.index[(raw._k == k) & (raw["Reference(PMID)"].astype(str) == str(r.pmid))]
    assert len(hit) == 1, f"{k} pmid {r.pmid}: {len(hit)} raw rows"
    assert raw.at[hit[0], "Effect"] == r.old_label, f"{k}: stored label {raw.at[hit[0], 'Effect']} != expected {r.old_label}"
    raw.at[hit[0], "Effect"] = r.new_label
    raw.at[hit[0], "Correct?"] = "Label corrected 2026-12-15 (plus7)"
with pd.ExcelWriter(P7 / "final_mapped.xlsx") as w: raw.drop(columns="_k").to_excel(w, sheet_name="unique_variants", index=False)
shutil.copy(P5 / "numbering_resolutions.csv", P7 / "numbering_resolutions.csv")
print(f"{len(fix)} labels corrected -> {P7 / 'final_mapped.xlsx'} ({len(raw)} raw rows)")
