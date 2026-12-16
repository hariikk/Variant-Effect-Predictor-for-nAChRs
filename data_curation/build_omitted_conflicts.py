# -*- coding: utf-8 -*-
"""Collect EVERY conflicting-label row that touches the v3 training table and put it in the omitted store.

Writes  data_curation/excluded/conflicts_all.xlsx   (clickable PMIDs/DOIs)  and  data_curation/excluded/conflict_row_keys.csv  (machine-readable keys used by
VEP Nachr2/scripts/build_final_plus4.py to physically remove these rows from the training table).

Conflict classes
  A_source_conflict   same species+gene+position+AA reported with different effects in the curated source workbooks (data_curation/excluded/effect_conflict.xlsx,
                      30 variants / 60 rows).  The merge step that built merging_data/final.xlsx collapsed each pair into ONE row with an arbitrarily chosen label; that row
                      is still in the v3 table -> removed here.
  B_new_vs_existing   the December-2026 literature pass found evidence that contradicts the curated label and it was never resolved (E45R, P272V, d D140N, a D138E).
  D_dedupe_dropped    within-species duplicate rows with different labels that loader.dedupe_variants() drops at load time (15 rows) -> now physically removed too.
  C_cross_species     same gene/position/mutant AA in two species with different labels (kept in training by default, listed for review; build_final_plus4.py --drop-cross-species removes them).
python -I data_curation/build_omitted_conflicts.py"""
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; V = REPO / "VEP Nachr2"
sys.path.insert(0, str(V))
import vep_nachr2.data.loader as L

mp = pd.read_excel(V / "data/raw/plus3/final_mapped.xlsx", sheet_name="unique_variants")
mp["row_id"] = np.arange(len(mp))
mp["sp"] = mp["Species"].astype(str).str.lower()
mp["op"] = pd.to_numeric(mp["original_position"], errors="coerce")
mp["pos"] = pd.to_numeric(mp["AA position"], errors="coerce")
mp["nkey"] = mp.sp + "|" + mp["nAChR subunit"].astype(str) + "|" + mp["Initial AA"].astype(str) + mp["op"].astype("Int64").astype(str) + mp["New AA"].astype(str)   # key used by final.xlsx / build_final_plus.py (reported numbering)

flags = {}                                   # row_id -> list of (class, note)
def flag(ids, cls, note):
    for i in ids: flags.setdefault(int(i), []).append((cls, note))

# ---- A: source-level conflicts
ec = pd.read_excel(REPO / "data_curation/excluded/effect_conflict.xlsx")
ec["sp"] = ec.Species.astype(str).str.lower()
A_variants = []
for (sp, g, p, w, m), x in ec.groupby(["sp", "nAChR subunit", "AA position", "Initial AA", "New AA"]):
    hit = mp[(mp.sp == sp) & (mp["nAChR subunit"] == g) & (mp["Initial AA"] == w) & (mp["New AA"] == m) & ((mp.op == p) | (mp.pos == p))]
    labels = " vs ".join(f"{r.Effect} (PMID {r._8})" for r in x.rename(columns={"Reference(PMID)": "_8"}).itertuples())
    flag(hit.row_id, "A_source_conflict", labels)
    A_variants.append((sp, g, p, w, m, labels, len(hit)))
print("A: variants", len(A_variants), "| present in v3 table:", sum(1 for a in A_variants if a[-1] > 0), "| rows flagged:", sum(a[-1] for a in A_variants))

# ---- B: unresolved new-vs-existing
B = [("human", "CHRNA1", "E", 45, "R", "existing LOF (PMID 16281039) vs GOF in two Auerbach-lab gating datasets (PMID 18040058 mouse, PMID 30635369 human; 16-56x higher gating)"),
     ("human", "CHRNA1", "P", 272, "V", "existing GOF vs Sine-lab theta2 table PMID 18663134: 1.2x wild type = no net effect"),
     ("human", "CHRND", "D", 140, "N", "existing LOF vs theta2-ratio rule = no net effect; PMID 26698174 abstract says it attenuates surface expression/apparent gating"),
     ("human", "CHRNA1", "D", 138, "E", "existing LOF (PMID 26698174) vs theta ratio 0.75 = no net effect")]
for sp, g, w, p, m, note in B:
    hit = mp[(mp.sp == sp) & (mp["nAChR subunit"] == g) & (mp["Initial AA"] == w) & (mp["New AA"] == m) & ((mp.op == p) | (mp.pos == p))]
    flag(hit.row_id, "B_new_vs_existing", note); print("B", g, w, p, m, "rows", len(hit))

# ---- D: within-species duplicates with different labels (what dedupe_variants drops at load)
lo = L.load_mutation_data(data_file="plus3/final_mapped.xlsx")
_, conf = L.dedupe_variants(lo)
for _, r in conf.iterrows():
    hit = mp[(mp.sp == r.species) & (mp["nAChR subunit"] == r.subunit) & (mp["Initial AA"] == r.wildtype_aa) & (mp["New AA"] == r.variant_aa) & (mp.pos == r.position) & (mp.Effect == r.effect) & (mp["Reference(PMID)"].astype(str) == str(r.pmid))]
    flag(hit.row_id, "D_dedupe_dropped", "duplicate variant, different labels, same species")
print("D rows flagged:", sum(1 for v in flags.values() if any(c == "D_dedupe_dropped" for c, _ in v)))

# ---- C: cross-species disagreements
sub = mp[mp.Effect.isin(["LOF", "GOF", "No net effect"]) & (mp["Modification type"] == "Substitution")].copy()
sub["vk"] = sub["nAChR subunit"] + "|" + sub.pos.astype("Int64").astype(str) + "|" + sub["New AA"].astype(str)
for k, x in sub.groupby("vk"):
    if x.sp.nunique() > 1 and x.Effect.nunique() > 1:
        flag(x.row_id, "C_cross_species", "same gene/position/mutant residue, species: " + ", ".join(f"{r.sp}={r.Effect}" for r in x.itertuples()))

rows = mp[mp.row_id.isin(flags)].copy()
rows["conflict_class"] = rows.row_id.map(lambda i: "+".join(sorted({c for c, _ in flags[i]})))
rows["conflict_note"] = rows.row_id.map(lambda i: " || ".join(sorted({n for _, n in flags[i]})))
rows["remove_from_v4"] = rows.conflict_class.map(lambda c: any(t in c for t in ("A_", "B_", "D_")))
cols = ["conflict_class", "remove_from_v4", "conflict_note", "Species", "nAChR subunit", "original_position", "AA position", "Initial AA", "New AA", "Effect", "Measuring Technique", "Pathology", "Reference(PMID)", "DOI", "Entry by", "mapping_status"]
rows = rows.sort_values(["conflict_class", "nAChR subunit", "pos", "New AA"])
print(rows.conflict_class.value_counts())
rows[["row_id", "nkey"] + cols].to_csv(REPO / "data_curation/excluded/conflict_row_keys.csv", index=False)

# the original 60 source rows (all of them, even the ones that are no longer in v3) go into sheet A as the full evidence
srcA = ec.drop(columns=["sp"]).sort_values(["nAChR subunit", "AA position", "Initial AA", "New AA"])
out = REPO / "data_curation/excluded/conflicts_all.xlsx"
readme = pd.DataFrame({"sheet": ["README", "v3_rows_flagged", "A_source_rows_all60", "C_cross_species_only"],
    "content": ["Every row in the v3 training table (VEP Nachr2/data/raw/plus3/final_mapped.xlsx) whose label conflicts with another source. Classes: A source-level conflict (merge picked one label arbitrarily), B unresolved new-vs-existing evidence, D within-species duplicates (dropped at load), C cross-species disagreement (kept in v4 by default).",
                "one row per flagged training row; remove_from_v4 = True for classes A/B/D; conflict_note says what contradicts what",
                "the original 60 rows (30 variants) from data_curation/excluded/effect_conflict.xlsx with their separate papers/techniques - use these to adjudicate each conflict from the papers",
                "cross-species disagreements only (same residue, different species, different label)"]})
with pd.ExcelWriter(out) as w:
    readme.to_excel(w, "README", index=False)
    rows[cols].to_excel(w, "v3_rows_flagged", index=False)
    srcA.to_excel(w, "A_source_rows_all60", index=False)
    rows[rows.conflict_class.str.contains("C_")][cols].to_excel(w, "C_cross_species_only", index=False)
# clickable PMID / DOI links (project rule)
from openpyxl import load_workbook
from openpyxl.styles import Font
wb = load_workbook(out)
for ws in wb.worksheets:
    hdr = {c.value: c.column for c in ws[1]}
    for name in ("Reference(PMID)", "DOI"):
        if name not in hdr: continue
        for r in range(2, ws.max_row + 1):
            c = ws.cell(r, hdr[name]); v = str(c.value or "").strip()
            if not v or v == "nan": continue
            first = v.replace("https://doi.org/", "").split(";")[0].strip()
            c.hyperlink = ("https://pubmed.ncbi.nlm.nih.gov/" + first + "/") if name.startswith("Ref") else ("https://doi.org/" + first)
            c.font = Font(color="0563C1", underline="single")
wb.save(out); print("wrote", out)
