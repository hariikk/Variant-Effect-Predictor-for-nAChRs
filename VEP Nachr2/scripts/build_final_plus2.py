# -*- coding: utf-8 -*-
"""plus2 = plus (910) + the numbering-recovered rows (numbering_resolutions_v2.csv): rows already in the curated table whose position frame could not be decided automatically but are fixed by a same-paper frame vote.
Output data/raw/plus2/final_mapped.xlsx. Recovered rows get Entry by = CC-verified-2026-12 so the 'original 763' subset is unchanged.   python scripts/build_final_plus2.py"""
import sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import normalize_positions as NP
P1, P2 = ROOT / "data/raw/plus", ROOT / "data/raw/plus2"; P2.mkdir(exist_ok=True)
shutil.copy(P1 / "final.xlsx", P2 / "final.xlsx")
orig = pd.read_csv(ROOT / "data/raw/numbering_resolutions.csv", dtype=object); v2 = pd.read_csv(ROOT / "data/raw/new_literature/numbering_resolutions_v2.csv", dtype=object)
pd.concat([orig, v2], ignore_index=True).to_csv(P2 / "numbering_resolutions.csv", index=False)
NP.RAW_DATA_DIR = P2; NP.RESOLUTIONS_CSV = P2 / "numbering_resolutions.csv"; NP.main()
mp = pd.read_excel(P2 / "final_mapped.xlsx", sheet_name="unique_variants")
n = 0
for _, r in v2.iterrows():
    m = (mp["nAChR subunit"] == r.gene) & (mp["Species"].astype(str).str.lower() == r.species.lower()) & (mp["original_position"].astype(str).str.replace(".0", "", regex=False) == str(r.reported_position)) & (mp["Initial AA"] == r.initial_aa) & (mp["New AA"] == r.new_aa)
    if m.sum() != 1: print("WARNING: expected 1 match", dict(r), int(m.sum())); continue
    mp.loc[m, "Entry by"] = "CC-verified-2026-12"; n += 1
    print("recovered:", r.gene, r.initial_aa, r.reported_position, r.new_aa, "->", int(mp.loc[m, "AA position"].iloc[0]), mp.loc[m, "mapping_status"].iloc[0], mp.loc[m, "Effect"].iloc[0])
print("tagged", n, "rows")
with pd.ExcelWriter(P2 / "final_mapped.xlsx") as w: mp.to_excel(w, sheet_name="unique_variants", index=False)
print("plus2 rows:", len(mp))
