# -*- coding: utf-8 -*-
"""Build the v6 training table.   python scripts/build_final_plus6.py [--drop-cross-species] [--no-new]
  base  = data/raw/plus3/final.xlsx (reported numbering, includes the 7 label corrections and the 180 hand-verified rows)
  minus = every conflicting row listed in data_curation/excluded/conflict_row_keys.csv with remove_from_v4=True  (classes A/B/D; + class C with --drop-cross-species)
  plus  = new_literature/new_rows_verified_v6.csv rows that are not yet in the base (the December hunt writes candidates_hunt_*.csv; run scripts/assemble_new_rows.py first)
  then the SAME numbering resolver (normalize_positions) and the SAME numbering QA as build_final_plus.py  ->  data/raw/plus6/final_mapped.xlsx
Rows that duplicate a base row with another label are reported in new_literature/overlap_report_plus6.csv and NOT added (they are conflicts -> add them to the omitted store by hand)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; REPO = ROOT.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
DROP_C = "--drop-cross-species" in sys.argv; NO_NEW = "--no-new" in sys.argv
PLUS = ROOT / "data/raw/plus6"; PLUS.mkdir(exist_ok=True)
base = pd.read_excel(ROOT / "data/raw/plus3/final.xlsx", sheet_name="unique_variants")
key = lambda d: d["Species"].astype(str).str.lower() + "|" + d["nAChR subunit"].astype(str) + "|" + d["Initial AA"].astype(str) + pd.to_numeric(d["AA position"], errors="coerce").astype("Int64").astype(str) + d["New AA"].astype(str)
base["nkey"] = key(base)
ck = pd.read_csv(REPO / "data_curation/excluded/conflict_row_keys.csv")
rm = ck[ck.remove_from_v4 | (DROP_C & ck.conflict_class.str.contains("C_"))]
rm_keys = set(rm.nkey) | set(pd.read_csv(REPO / 'data_curation/excluded/conflict_row_keys_plus6.csv').nkey)   # + class F: hunt rows that contradict an existing row (both sides go to the omitted store)
hit = base[base.nkey.isin(rm_keys)]
print(f"conflict rows to remove: {len(rm_keys)} keys -> {len(hit)} rows in base ({len(base)} rows)")
base = base[~base.nkey.isin(rm_keys)].drop(columns="nkey")
# PMID clean-up (datacheck/AUDIT_REPORT_2026-12-14.md D4): 9 cited PMIDs are other papers. 26340455 is a typo of 26340537; the other 8 are dropped. A row left without any valid PMID has no source -> removed (class E).
import re as _re
BOGUS = {"15568807", "16251438", "17158315", "18817371", "30337385", "33740418", "7611281", "8346083"}; FIXPM = {"26340455": "26340537"}
def _clean(v):
    t = [FIXPM.get(x, x) for x in _re.findall(r"\d{5,9}", str(v))]; t = [x for x in t if x not in BOGUS]
    return "; ".join(dict.fromkeys(t))
cleaned = base["Reference(PMID)"].map(_clean); nosrc = base[cleaned == ""]
nosrc.to_csv(REPO / "data_curation/excluded/no_valid_source_rows.csv", index=False)
print(f"PMID clean-up: {int((cleaned != base['Reference(PMID)'].astype(str)).sum())} rows changed, {len(nosrc)} rows without any valid PMID removed (-> data_curation/excluded/no_valid_source_rows.csv)")
base = base[cleaned != ""].copy(); base["Reference(PMID)"] = cleaned[cleaned != ""]
add = pd.DataFrame()
if not NO_NEW:
    new = pd.read_csv(ROOT / "data/raw/new_literature/new_rows_verified_v6.csv", dtype={"pmid": str}); new = new[new.include == True].copy()
    rows = pd.DataFrame({"Species": new.species, "nAChR subunit": new.gene, "Modification type": "Substitution", "AA position": new.native_pos, "Initial AA": new.wt, "New AA": new.mt, "Effect": new.effect,
                         "Measuring Technique": new.technique, "Pathology": new.get("pathology", np.nan), "Reference(PMID)": new.pmid, "DOI": "https://doi.org/" + new.doi.astype(str),
                         "Entry by": "CC-verified-2026-12", "n_papers": 1, "n_rows_merged": 1, "Correct?": "Yes"})
    rows["nkey"] = key(rows)
    allbase = pd.read_excel(ROOT / "data/raw/plus3/final.xlsx", sheet_name="unique_variants"); allbase["nkey"] = key(allbase)      # compare against the FULL plus3 base (also the removed conflict rows)
    lab = allbase.groupby("nkey")["Effect"].apply(set).to_dict(); rep = []; keep = []
    _adj = pd.read_csv(ROOT / "data/raw/new_literature/adjudicated_keys.csv"); ADJ = {}                                       # manual adjudications of conflicts (reason recorded in the csv)
    for _r in _adj.itertuples(): _sp, _g, _v = _r.variant_key.split("|"); ADJ[_sp + "|" + _g + "|" + _v[0] + _v[1:-1] + _v[-1]] = _r.decision
    for i, r in rows.iterrows():
        prev = lab.get(r.nkey)
        if prev is None or (r.nkey in ADJ and r.Effect == ADJ[r.nkey]): keep.append(i)
        else: rep.append((r.nkey, r.Effect, ";".join(prev), "agree" if r.Effect in prev else "CONFLICT", r["Reference(PMID)"]))
    pd.DataFrame(rep, columns=["variant_key", "new_label", "existing_label", "status", "new_pmid"]).to_csv(ROOT / "data/raw/new_literature/overlap_report_plus6.csv", index=False)
    add = rows.loc[keep].drop(columns="nkey"); print(f"{len(rows)} verified rows -> {len(add)} genuinely new vs plus3; overlap with plus3: {len(rep)} ({sum(1 for r in rep if r[3] == 'CONFLICT')} conflicts, not added)")
merged = pd.concat([base, add], ignore_index=True)
with pd.ExcelWriter(PLUS / "final.xlsx") as w: merged.to_excel(w, sheet_name="unique_variants", index=False)
import normalize_positions as NP
pd.concat([pd.read_csv(ROOT / "data/raw/plus3/numbering_resolutions.csv", dtype=object), pd.read_csv(ROOT / "data/raw/new_literature/numbering_resolutions_v3.csv", dtype=object)], ignore_index=True).to_csv(PLUS / "numbering_resolutions.csv", index=False)
NP.RAW_DATA_DIR = PLUS; NP.RESOLUTIONS_CSV = PLUS / "numbering_resolutions.csv"   # plus3 resolutions + new_literature/numbering_resolutions_v3.csv (written by this script below)
NP.main()
mp = pd.read_excel(PLUS / "final_mapped.xlsx", sheet_name="unique_variants")
v2 = pd.read_csv(ROOT / "data/raw/new_literature/numbering_resolutions_v2.csv", dtype=object)          # numbering-recovered rows (same-paper frame vote) are tagged as new, as in plus3
for _, r in v2.iterrows():
    m = (mp["nAChR subunit"] == r.gene) & (mp["Species"].astype(str).str.lower() == r.species.lower()) & (mp["original_position"].astype(str).str.replace(".0", "", regex=False) == str(r.reported_position)) & (mp["Initial AA"] == r.initial_aa) & (mp["New AA"] == r.new_aa)
    if m.sum() == 1: mp.loc[m, "Entry by"] = "CC-verified-2026-12"
newm = mp["Entry by"] == "CC-verified-2026-12"
ok = mp.mapping_status.isin(["precursor", "mature", "precursor+ortholog", "mature+ortholog", "joint+ortholog", "manual_override"])     # unambiguous resolutions only (same QA as build_final_plus.py)
bad = mp[newm & ~ok]
if len(bad): print("DROPPED by numbering QA:", len(bad)); print(bad[["Species", "nAChR subunit", "original_position", "Initial AA", "New AA", "Effect", "mapping_status"]].to_string())
mp = mp[~(newm & ~ok)]
with pd.ExcelWriter(PLUS / "final_mapped.xlsx") as w: mp.to_excel(w, sheet_name="unique_variants", index=False)
print("plus6 rows:", len(mp), "| CC-verified (all):", int((mp["Entry by"] == "CC-verified-2026-12").sum()))
