# -*- coding: utf-8 -*-
"""Excel export of the new verified rows with clickable PMID / DOI hyperlinks (project rule).   python scripts/export_new_rows_xlsx.py"""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font
a = pd.read_excel("data/raw/plus3/final_mapped.xlsx", sheet_name="unique_variants"); n = a[a["Entry by"] == "CC-verified-2026-12"].copy()
ev = pd.read_csv("data/raw/new_literature/new_rows_verified.csv", dtype={"pmid": str})
ev["key"] = ev.species.str.lower() + "|" + ev.gene + "|" + ev.wt + ev.native_pos.astype(int).astype(str) + ev.mt
n["key"] = n["Species"].str.lower() + "|" + n["nAChR subunit"] + "|" + n["Initial AA"] + pd.to_numeric(n["original_position"], errors="coerce").fillna(0).astype(int).astype(str) + n["New AA"]
m = n.merge(ev[["key", "label_basis", "evidence", "fold_keq", "reported_pos"]], on="key", how="left")
out = m[["Species", "nAChR subunit", "reported_pos", "original_position", "AA position", "Initial AA", "New AA", "Effect", "label_basis", "fold_keq", "evidence", "Measuring Technique", "Reference(PMID)", "DOI", "mapping_status"]].rename(
    columns={"reported_pos": "position as reported", "original_position": "position in resolver frame", "AA position": "human precursor position", "fold_keq": "fold change used"})
ov = pd.read_csv("data/raw/new_literature/overlap_report.csv", dtype={"new_pmid": str}); homo = pd.read_csv("data/raw/cysloop_aug_v3.csv", dtype={"pmid": str})
ex = ev[~ev.include.astype(bool)][["species", "gene", "native_pos", "wt", "mt", "effect", "exclusion_reason", "evidence", "pmid"]]
lc = pd.read_csv("data/raw/new_literature/label_corrections.csv", dtype={"source_pmid": str}); nr = pd.read_csv("data/raw/new_literature/numbering_resolutions_v2.csv", dtype=str)
path = "results/new_rows_verified.xlsx"
with pd.ExcelWriter(path) as w:
    out.to_excel(w, "new_rows", index=False); ov.to_excel(w, "overlap_with_curated", index=False)
    homo[["homolog", "src_wt", "src_pos", "subunit", "position", "wildtype_aa", "variant_aa", "effect", "map_quality", "struct_dist", "pmid", "doi", "technique"]].to_excel(w, "homolog_training_only", index=False)
    ex.to_excel(w, "excluded", index=False); lc.to_excel(w, "label_corrections", index=False); nr.to_excel(w, "numbering_recovered", index=False)
wb = load_workbook(path)
for ws in wb.worksheets:
    hdr = {c.value: c.column for c in ws[1]}
    for key, url in (("Reference(PMID)", "https://pubmed.ncbi.nlm.nih.gov/{}/"), ("pmid", "https://pubmed.ncbi.nlm.nih.gov/{}/"), ("new_pmid", "https://pubmed.ncbi.nlm.nih.gov/{}/"), ("source_pmid", "https://pubmed.ncbi.nlm.nih.gov/{}/"), ("DOI", None), ("doi", None)):
        if key not in hdr: continue
        for r in range(2, ws.max_row + 1):
            c = ws.cell(r, hdr[key]); v = str(c.value or "").strip()
            if not v or v == "nan": continue
            if url:
                first = v.split(";")[0].strip(); c.hyperlink = url.format(first); c.font = Font(color="0563C1", underline="single")
            else:
                c.hyperlink = v if v.startswith("http") else "https://doi.org/" + v; c.font = Font(color="0563C1", underline="single")
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
    ws.freeze_panes = "A2"
wb.save(path); print(path, len(out), len(ov), len(homo), len(ex))
