"""Export the hunt rows with their fate (new / corroboration / conflict / dropped by numbering QA) to data_hunt/hunt_rows_20261214.xlsx with clickable PMID/DOI links."""
import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import Font
REPO = Path(__file__).resolve().parents[1]; V = REPO / "VEP Nachr2"
h = pd.read_csv(V / "data/raw/new_literature/candidates_hunt_20261214.csv", dtype={"pmid": str})
o = pd.read_csv(V / "data/raw/new_literature/overlap_report_plus4.csv", dtype=str); ov = dict(zip(o.variant_key, o.status))
m = pd.read_excel(V / "data/raw/plus4/final_mapped.xlsx")
inmap = set(zip(m.Species.str.lower(), m["nAChR subunit"], m["Initial AA"], pd.to_numeric(m.original_position, errors="coerce").astype("Int64"), m["New AA"]))
fate = []
for r in h.itertuples():
    k = f"{r.species.lower()}|{r.gene}|{r.wt}{r.native_pos}{r.mt}"
    if k in ov: fate.append("corroboration (already in table, same label)" if ov[k] == "agree" else "CONFLICT with existing (not added)")
    else: fate.append("NEW row in plus4" if any((r.species.lower(), r.gene, r.wt, p, r.mt) in inmap for p in (r.native_pos, 293 if (r.gene == "CHRNA4" and r.native_pos == 261) else r.native_pos)) else "dropped by numbering QA (ambiguous frame)")
h["fate"] = fate; h["PMID"] = h.pmid; h["DOI"] = "https://doi.org/" + h.doi
cols = ["fate", "species", "gene", "native_pos", "wt", "mt", "effect", "label_basis", "evidence", "technique", "PMID", "DOI", "year", "source_table"]
out = Path(__file__).resolve().parent / "hunt_rows_20261214.xlsx"; h[cols].to_excel(out, index=False)
wb = load_workbook(out); ws = wb.active; hdr = {c.value: c.column for c in ws[1]}
for r in range(2, ws.max_row + 1):
    for nm in ("PMID", "DOI"):
        c = ws.cell(r, hdr[nm]); v = str(c.value or "")
        if v: c.hyperlink = ("https://pubmed.ncbi.nlm.nih.gov/" + v + "/") if nm == "PMID" else v; c.font = Font(color="0563C1", underline="single")
wb.save(out); print(h.fate.value_counts().to_string())
