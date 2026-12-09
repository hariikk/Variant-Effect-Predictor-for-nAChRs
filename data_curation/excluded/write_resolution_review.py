"""Write numbering_resolutions_review.xlsx: resolved (auto-applied) + unresolved
(flagged) numbering rows, with clickable DOI/PMID links and a note per row."""
import sys, re
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent.parent.parent
MAPPED = REPO / "VEP Nachr2" / "data" / "raw" / "final_mapped.csv"
OUT = Path(__file__).resolve().parent / "numbering_resolutions_review.xlsx"

LINK_FONT = Font(color="0563C1", underline="single")
VALID = set("ACDEFGHIKLMNPQRSTVWY")


def is_sub(wt, mt):
    return len(wt) == 1 and wt in VALID and len(mt) == 1 and mt in VALID


# curated notes keyed by (gene, reported_position, wt, mt)
NOTES = {
    ("CHRNA4", "Y190", "Y", "F"):
        "LIKELY WRONG GENE: 'aY190F' in the papers is the alpha1 (CHRNA1) binding-loop Tyr. "
        "CHRNA4[190]=D, CHRNA1[190]=F; mature alpha1 Y190 = precursor 210. Verify gene & frame.",
    ("CHRNA7", "Q57", "Q", "E"):
        "species is NaN (no_reference). CHRNA7 has a reference — check Species / entry before retrying.",
    ("CHRNA7", "L247", "L", "T"):
        "alpha7 M2 gate leucine. Zhang 2011: chicken L247T == human L248T == precursor 270. "
        "May be the SAME residue as the L270T row. Do NOT auto-guess.",
    ("CHRNA7", "L250", "L", "T"):
        "alpha7 M2 leucine, mature-numbered (see L247T). Needs frame decision.",
    ("CHRNA7", "D197", "D", "A"):
        "alpha7 D197 (mature) — sibling row D197N resolved to precursor 219 (mature). Likely 219.",
    ("CHRNA4", "R487", "R", "Q"):
        "PMID 19628475 is precursor-numbered (5 same-paper rows) -> precursor 487. Multi-PMID; verify.",
    ("CHRNA4", "S247", "S", "F"):
        "Same ADNFLE M2 mutation as S248F/S252L (Ser247=Ser248=Ser252 across papers). M2 Ser; map carefully.",
    ("CHRNA4", "S248", "S", "F"):
        "Same ADNFLE M2 mutation as S247F/S252L (Ser247=Ser248=Ser252 across papers). M2 Ser; map carefully.",
    ("CHRNA4", "S252", "S", "L"):
        "Same ADNFLE M2 mutation family as S247F/S248F. M2 Ser; map carefully.",
    ("CHRNA3", "L279", "L", "T"):
        "alpha3 M2 9' gate leucine (Boorman, 'a3Leu279Thr'), mature-numbered. Precursor ~309-310; verify.",
    ("CHRNB1", "L263", "L", "M"):
        "Gomez 1996: MOUSE beta1 L263M (mature). Mouse sigpep 23 -> native precursor 286; verify ortholog.",
    ("CHRNB3", "V237", "V", "S"):
        "Broadbent 2006 beta3 V237S ('b3VS'). Likely mature; verify offset.",
    ("CHRNB2", "M368", "M", "A"):
        "Rat beta2 M368 (M4 helix, fphys 2022). Rat sigpep 24 -> native precursor 392; verify ortholog.",
    ("CHRNA9", "I56", "I", "T"):
        "Azam 2012: human alpha9 Ile56 (mature). ref[78]=T not I — check alpha9 signal-peptide length.",
    ("CHRNA4", "T124", "T", "C"):
        "PMID 20650284 also cited for CHRNA7 Y151C (mature). Gene/PMID assignment looks suspect; verify.",
    ("CHRNE", "G-8", "G", "R"):
        "Signal-peptide position (negative). eG-8R is a signal-peptide variant — special handling, not a normal missense.",
}

# generic notes by situation
def note_for(row):
    gene = str(row["nAChR subunit"]).strip().upper()
    wt = str(row["Initial AA"]).strip().upper()
    mt = str(row["New AA"]).strip().upper()
    rep = str(row["original_position"]).strip()
    st = str(row["mapping_status"]).strip()
    key = (gene, rep, wt, mt)
    if key in NOTES:
        return NOTES[key]
    if not is_sub(wt, mt):
        if "/" in rep or "+" in rep or "/" in wt or "+" in wt or "/" in mt:
            return "double/triple mutant — park in excluded/multi_mutation.xlsx (not a single substitution)."
        return "non-substitution (deletion/frameshift/insertion) — exclude from the VEP."
    if gene == "CHRNA8":
        return "CHRNA8 is not one of the 16 canonical genes — exclude."
    if st == "no_match":
        return "reported position is off-frame/out-of-range — read the source paper."
    return "needs paper: decide mature vs precursor numbering."


fm = pd.read_csv(MAPPED, dtype=object)
fm["pmid"] = fm["Reference(PMID)"].astype(str).str.replace(r"\.0$", "", regex=True)

resolved = fm[fm["mapping_status"] == "manual_override"].copy()
unresolved = fm[fm["AA position"].isna()].copy()

keep = ["Species", "nAChR subunit", "original_position", "Initial AA", "New AA",
        "Effect", "mapping_status", "pmid", "DOI"]

def sheet(df, notes=False):
    out = df[keep].rename(columns={
        "nAChR subunit": "gene", "original_position": "reported_position",
        "Initial AA": "wt", "New AA": "mt", "mapping_status": "status",
        "pmid": "PMID", "DOI": "DOI",
    }).copy()
    if notes:
        out["note"] = df.apply(note_for, axis=1)
    return out

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    sheet(resolved).to_excel(xw, sheet_name="resolved_applied", index=False)
    sheet(unresolved, notes=True).to_excel(xw, sheet_name="unresolved_flag", index=False)

# clickable links
from openpyxl import load_workbook
wb = load_workbook(OUT)
for ws in wb.worksheets:
    hdr = {c.column: str(c.value).strip() for c in ws[1] if c.value is not None}
    for col, name in hdr.items():
        if "DOI" in name or "PMID" in name:
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(row=r, column=col)
                if cell.value is None or str(cell.value).strip() == "":
                    continue
                v = str(cell.value).strip()
                if "DOI" in name:
                    v = v.lower().replace("doi:", "").strip()
                    url = ("https://doi.org/" + v) if v else None
                else:
                    v = v.split(".")[0].strip()
                    url = ("https://pubmed.ncbi.nlm.nih.gov/" + v) if v.isdigit() else None
                if url:
                    cell.hyperlink = url
                    cell.font = LINK_FONT
wb.save(OUT)

print(f"wrote {OUT}")
print(f"  resolved_applied: {len(resolved)} rows")
print(f"  unresolved_flag : {len(unresolved)} rows")
