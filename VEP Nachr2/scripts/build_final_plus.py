# -*- coding: utf-8 -*-
"""Merge hand-verified new nAChR rows (data_curation/raw/new_rows_verified.csv) into the curated variant table and map positions.
 data/raw/final.xlsx (unique_variants)  +  new rows  ->  data/raw/plus/final.xlsx  ->  normalize_positions  ->  data/raw/plus/final_mapped.xlsx
Rows that duplicate an existing (species, gene, wt, native pos, mt) with the same effect are reported as corroboration and not added; rows that conflict
with an existing label are reported and NOT added.   python scripts/build_final_plus.py"""
import sys, importlib
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "plus"            # python scripts/build_final_plus.py [plus|plus3]  (plus3 also applies numbering_resolutions_v2.csv)
PLUS = ROOT / "data/raw" / OUT; PLUS.mkdir(exist_ok=True)
base = pd.read_excel(ROOT / "data/raw/final.xlsx", sheet_name="unique_variants")
new = pd.read_csv(ROOT / "data/raw/new_literature/new_rows_verified.csv", dtype={"pmid": str})
new = new[new.include == True].copy()
rows = pd.DataFrame({"Species": new.species, "nAChR subunit": new.gene, "Modification type": "Substitution", "AA position": new.native_pos, "Initial AA": new.wt,
                     "New AA": new.mt, "Effect": new.effect, "Measuring Technique": new.technique, "Pathology": new.get("pathology", np.nan),
                     "Reference(PMID)": new.pmid, "DOI": "https://doi.org/" + new.doi.astype(str), "Entry by": "CC-verified-2026-12", "n_papers": 1, "n_rows_merged": 1, "Correct?": "Yes"})
key = lambda d: d["Species"].astype(str).str.lower() + "|" + d["nAChR subunit"].astype(str) + "|" + d["Initial AA"].astype(str) + pd.to_numeric(d["AA position"], errors="coerce").astype("Int64").astype(str) + d["New AA"].astype(str)
bk = base.assign(k=key(base)).groupby("k")["Effect"].apply(set).to_dict()
keep = []; overlap = []
for i, r in rows.assign(k=key(rows)).iterrows():
    prev = bk.get(r.k)
    if prev is None: keep.append(i)
    elif r["Effect"] in prev: print("corroboration (already present, same label):", r.k, r["Effect"]); overlap.append((r.k, r["Effect"], ";".join(prev), "agree", r["Reference(PMID)"]))
    else: print("CONFLICT with existing label, not added:", r.k, "new", r["Effect"], "existing", prev); overlap.append((r.k, r["Effect"], ";".join(prev), "CONFLICT", r["Reference(PMID)"]))
pd.DataFrame(overlap, columns=["variant_key", "new_label", "existing_label", "status", "new_pmid"]).to_csv(ROOT / "data/raw/new_literature/overlap_report.csv", index=False)
add = rows.loc[keep]; print(f"{len(rows)} verified rows -> {len(add)} genuinely new")
merged = pd.concat([base, add], ignore_index=True)
if OUT != "plus":                                    # label corrections: existing labels that contradict their own source paper (text + table), see label_corrections.csv
    lc = pd.read_csv(ROOT / "data/raw/new_literature/label_corrections.csv", dtype=str)
    for _, r in lc.iterrows():
        m = (merged["nAChR subunit"] == r.gene) & (merged["Species"].astype(str).str.lower() == r.species.lower()) & (pd.to_numeric(merged["AA position"], errors="coerce") == int(r.native_pos)) & (merged["Initial AA"] == r.wt) & (merged["New AA"] == r.mt) & (merged["Effect"] == r.old_label)
        assert m.sum() == 1, (dict(r), int(m.sum())); merged.loc[m, "Effect"] = r.new_label; merged.loc[m, "Correct?"] = "label corrected 2026-12 (label_corrections.csv)"
    print("label corrections applied:", len(lc))
with pd.ExcelWriter(PLUS / "final.xlsx") as w: merged.to_excel(w, sheet_name="unique_variants", index=False)
import normalize_positions as NP
NP.RAW_DATA_DIR = PLUS
v2 = pd.read_csv(ROOT / "data/raw/new_literature/numbering_resolutions_v2.csv", dtype=object) if OUT != "plus" else None
if v2 is not None:
    pd.concat([pd.read_csv(ROOT / "data/raw/numbering_resolutions.csv", dtype=object), v2], ignore_index=True).to_csv(PLUS / "numbering_resolutions.csv", index=False); NP.RESOLUTIONS_CSV = PLUS / "numbering_resolutions.csv"
NP.main()
print("wrote", PLUS / "final_mapped.xlsx")
# ---- automatic QA on the NEW rows: keep only unambiguous numbering resolutions (wt residue matched at the reported position or at +signal-peptide, no guesses)
mp = pd.read_excel(PLUS / "final_mapped.xlsx", sheet_name="unique_variants")
if v2 is not None:                                    # numbering-recovered rows (same-paper frame vote): tag as new so the 'original 763' subset is unchanged
    for _, r in v2.iterrows():
        m = (mp["nAChR subunit"] == r.gene) & (mp["Species"].astype(str).str.lower() == r.species.lower()) & (mp["original_position"].astype(str).str.replace(".0", "", regex=False) == str(r.reported_position)) & (mp["Initial AA"] == r.initial_aa) & (mp["New AA"] == r.new_aa)
        assert m.sum() == 1, dict(r); mp.loc[m, "Entry by"] = "CC-verified-2026-12"
    print("tagged", len(v2), "numbering-recovered rows")
newm = mp["Entry by"] == "CC-verified-2026-12"
ok = mp.mapping_status.isin(["precursor", "mature", "precursor+ortholog", "mature+ortholog", "joint+ortholog"]) | ((mp.mapping_status == "manual_override") if v2 is not None else False)   # manual_override among tagged rows = the numbering-recovered rows
bad = mp[newm & ~ok]
if len(bad):
    print("DROPPED by numbering QA:", len(bad)); print(bad[["Species", "nAChR subunit", "original_position", "Initial AA", "New AA", "Effect", "mapping_status"]].to_string())
mp = mp[~(newm & ~ok)]
with pd.ExcelWriter(PLUS / "final_mapped.xlsx") as w: mp.to_excel(w, sheet_name="unique_variants", index=False)
print("final plus rows:", len(mp), "| new rows kept:", int((mp["Entry by"] == "CC-verified-2026-12").sum()))
