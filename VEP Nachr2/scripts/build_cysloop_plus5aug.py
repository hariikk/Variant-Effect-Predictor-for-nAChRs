"""plus5 + the 51 structure-mapped Cys-loop homolog rows (cysloop_aug_v3.csv, mapped onto human CHRNA7) as ONE workbook, so the normal feature builder can featurise them:
data/raw/plus5aug/final_mapped.xlsx; aug rows carry Entry by = 'cysloop_aug_v3' (training-only in scripts/audit_cysloop_final.py). Aug rows that duplicate a real CHRNA7 variant are skipped.
python scripts/build_cysloop_plus5aug.py"""
import pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
m = pd.read_excel(ROOT / "data/raw/plus5/final_mapped.xlsx", sheet_name="unique_variants")
a = pd.read_csv(ROOT / "data/raw/cysloop_aug_v3.csv", dtype={"pmid": str})
have = set(zip(m["nAChR subunit"], m["AA position"], m["Initial AA"], m["New AA"]))
rows = []
for r in a.itertuples():
    if (r.subunit, r.position, r.wildtype_aa, r.variant_aa) in have: continue
    rows.append({"Species": "Human", "nAChR subunit": r.subunit, "Modification type": "Substitution", "AA position": int(r.position), "Initial AA": r.wildtype_aa, "New AA": r.variant_aa,
                 "Effect": r.effect, "Measuring Technique": r.technique, "Pathology": r.pathology, "Reference(PMID)": r.pmid, "DOI": r.doi, "Entry by": "cysloop_aug_v3",
                 "n_papers": 1, "n_rows_merged": 1, "Correct?": "Yes", "original_position": int(r.position), "mapping_status": "cysloop_structalign"})
out = pd.concat([m, pd.DataFrame(rows)], ignore_index=True)
d = ROOT / "data/raw/plus5aug"; d.mkdir(exist_ok=True)
with pd.ExcelWriter(d / "final_mapped.xlsx") as w: out.to_excel(w, sheet_name="unique_variants", index=False)
print(len(m), "+", len(rows), "aug rows ->", len(out), "| skipped duplicates:", len(a) - len(rows)); print(pd.DataFrame(rows).Effect.value_counts().to_dict())
