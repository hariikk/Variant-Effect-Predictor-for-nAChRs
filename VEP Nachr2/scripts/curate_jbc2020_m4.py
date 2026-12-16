# -*- coding: utf-8 -*-
"""Thompson et al. 2020 JBC (PMID 32527728, human adult muscle nAChR, TEVC oocytes): full alpha-M4 Ala scan + aromatic table, parsed from the PMC HTML tables.
Same rule as curate_ec50_tables.py: EC50 mut/WT >= 3 LOF; <= 1/3 GOF; 'No significant current' LOF; NNE only when 0.67-1.5 AND not flagged p<0.001; else dropped.
Numbering: human alpha1 MATURE numbering (wt residue checked at position+20 for every row). Frame-ambiguous rows get an explicit +20 override.
Output: data/raw/new_literature/candidates_jbc2020.csv (+ appends to numbering_overrides.csv)    python scripts/curate_jbc2020_m4.py"""
import re, sys, html, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
from vep_nachr2.data.reference import load_reference_sequence
ref = load_reference_sequence("CHRNA1"); D = ROOT / "data/raw/new_literature"
t = open(ROOT / "data/raw/literature/html/PMC7415963.html", encoding="utf-8").read(); tabs = re.findall(r"<table.*?</table>", t, re.S)
def cells(tr): return [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c))).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
TOK = re.compile(r"^([A-Z])(\d{2,3})([A-Z])$"); WT = 7.61; rows = []; ovr = []
for ti, ec in ((0, 1), (2, 2)):
    for tr in re.findall(r"<tr.*?</tr>", tabs[ti], re.S):
        c = cells(tr); m = TOK.match(c[0]) if c else None
        if not m or len(c) <= ec: continue
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        if ref[pos + 19] != wt: print("wt mismatch at +20, skipped:", c[0]); continue
        cell = c[ec]; sig = cell.endswith("b")
        if cell.lower().startswith("no current"): eff, ratio = "LOF", None
        elif re.match(r"^[0-9.]+(?: ± [0-9.]+)?b?$", cell):
            ratio = float(cell.split()[0].rstrip("b")) / WT
            eff = "LOF" if ratio >= 3 else "GOF" if ratio <= 1 / 3 else ("No net effect" if (0.67 <= ratio <= 1.5 and not sig) else None)
        else: continue
        if eff is None: continue
        both = pos <= len(ref) and ref[pos - 1] == wt            # frame-ambiguous (wt also matches the precursor numbering) -> explicit +20 override
        if both: ovr.append(("Human", "CHRNA1", pos, wt, pos + 20))
        rows.append(dict(species="Human", gene="CHRNA1", native_pos=pos, wt=wt, mt=mt, effect=eff, label_basis="ec50_ratio(>=3 LOF,<=1/3 GOF,no current LOF; NNE 0.67-1.5 and not significant)", fold_keq=ratio,
                         evidence=f"PMC7415963 table{ti+1}: " + " | ".join(c)[:160] + f" ; WT EC50 {WT} uM", technique="TEVC (oocytes), human adult muscle nAChR", pmid="32527728", doi="10.1074/jbc.RA120.013751", year=2020, source_table=f"tbl{ti+1}"))
d = pd.DataFrame(rows).drop_duplicates(["gene", "native_pos", "wt", "mt"]); print(len(d), "labelled rows"); print(d.effect.value_counts().to_dict())
d.to_csv(D / "candidates_jbc2020.csv", index=False)
ov = pd.read_csv(D / "numbering_overrides.csv", dtype=str)
for r in ovr:
    if not ((ov.species == r[0]) & (ov.gene == r[1]) & (ov.native_pos == str(r[2])) & (ov.wt == r[3])).any(): ov.loc[len(ov)] = [r[0], r[1], str(r[2]), r[3], str(r[4])]; print("override added:", r)
ov.to_csv(D / "numbering_overrides.csv", index=False)
