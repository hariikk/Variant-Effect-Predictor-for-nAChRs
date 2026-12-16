"""Step 4: row-level audit flags for the v3 training table -> datacheck/output/v3_row_flags.xlsx (clickable PMIDs/DOIs).  python -I -X utf8 datacheck/verify_v3/04_flags.py"""
import sys, re, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "VEP Nachr2"))
import vep_nachr2.data.loader as L
VER = sys.argv[1] if len(sys.argv) > 1 else "plus3"
df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{VER}/final_mapped.xlsx")); df = df.reset_index(drop=True)
T = json.loads((HERE / "pmid_titles.json").read_text(encoding="utf-8"))
toks = lambda v: L._pmid_tokens(v)
# PMIDs whose PubMed title is about something else entirely (wrong / typo PMID in the curated table)
BOGUS = {"15568807", "16251438", "17158315", "18817371", "26340455", "30337385", "33740418", "7611281", "8346083"}
# papers where the label describes the change in a DRUG / TOXIN / MODULATOR effect (ligand pharmacology), not intrinsic receptor function
PHARM = {"25740413": "RgIA conotoxin", "22774872": "RgIA conotoxin", "37239959": "TxIB conotoxin", "30025921": "peptide toxins species specificity", "18299323": "alpha-conotoxin selectivity", "22751014": "BuIA conotoxin",
         "24100032": "AuIB conotoxin", "15609996": "ImI/ImII conotoxin", "30249616": "alpha-conotoxin potency", "39608712": "Vc1.1 conotoxin", "41712615": "monodisulfide conotoxin", "26330550": "alpha-conotoxins", "26395518": "aD-GeXXA conotoxin",
         "18295795": "RgIA conotoxin", "15213292": "GTS-21 selectivity", "20463059": "ivermectin", "31221718": "PAM binding site", "26025967": "desformylflustrabromine PAM", "32690627": "TQS stereoisomers", "39393466": "neonicotinoids",
         "42228531": "PAM", "20803082": "quercetin PAM", "26742843": "allosteric activation", "30944209": "allosteric agonism", "21957249": "PAM potentiation", "30348894": "unrelated activator", "18842832": "competitive antagonists",
         "17293883": "neuromuscular blockers", "20823218": "tethered agonist analogs", "23229547": "cytisine/NS3861 efficacy", "12237258": "toluene inhibition", "18523135": "physostigmine", "30302403": "alcohol modulation", "24085295": "alpha6 expression"}
CHIMERA = {"16118362": "alpha7-5HT3A chimera", "16364316": "alpha7-5HT3A chimera", "16407231": "5-HT3A / nAChR cytoplasmic loop", "24637639": "AChBP", "17643119": "crystal structure (alpha1-bungarotoxin)", "27493220": "crystal structure ECD"}
# rows measured on an ENGINEERED background (the reference receptor is not wild type): label = effect relative to the background receptor, often a double mutant
BACKGROUND = {"20650284": ("Cys-null C116S background; every Cys scan row is a double mutant", lambda r: r.variant_aa == "C"), "26742843": ("C116S Cys-null pseudo-wild-type for the Cys mutants", lambda r: r.variant_aa == "C"),
              "35600303": ("rat alpha4 L9'A gain-of-function 'wild type'", lambda r: True), "24886653": ("beta3 V9'S gain-of-function co-subunit in every receptor", lambda r: True)}
# bulk single-paper Ala-scan clusters (>=30 rows from one paper, ~95 % one class): real data, but they dominate class balance and are trivially predictable within the scanned helix
BULK = {"35679899": "human muscle AChR M4 Ala scan (alpha/beta/delta/epsilon)", "32527728": "human alpha1 M4 Ala scan"}
PHOSPHO = {"25957813": "phosphosite S/T->A/D scan (rat a4)", "26103136": "PKC phosphorylation"}
ck = pd.read_csv(REPO / "data_curation/excluded/conflict_row_keys.csv")
df["row_key"] = df.species + "|" + df.subunit + "|" + df.wildtype_aa + df.original_position.astype(str).str.replace(r"\.0$", "", regex=True) + df.variant_aa
ckeys = {}
for r in ck.itertuples():
    k = (str(r.Species).lower() + "|" + r._5 + "|" + r._11 + str(r.original_position).replace(".0", "") + r._12) if False else None
fl = []
for i, r in df.iterrows():
    t = toks(r.pmid); f = []
    if t and all(p in BOGUS for p in t): f.append("F1_all_PMIDs_unrelated")
    elif any(p in BOGUS for p in t): f.append("F2_some_PMID_unrelated")
    if t and all(p in PHARM for p in t): f.append("F3_ligand_pharmacology:" + "/".join(sorted({PHARM[p] for p in t})))
    if any(p in CHIMERA for p in t): f.append("F4_chimera_or_nonnAChR:" + "/".join(sorted({CHIMERA[p] for p in t if p in CHIMERA})))
    if "wt_mismatch" in str(r.mapping_status): f.append("F5_ortholog_wt_mismatch")
    if re.search(r"typo|isoform", str(r.mapping_status)): f.append("F6_numbering_guessed(" + str(r.mapping_status) + ")")
    if any(p in PHOSPHO for p in t): f.append("F7_phospho:" + "/".join(sorted({PHOSPHO[p] for p in t if p in PHOSPHO})))
    for p in t:
        if p in BACKGROUND and BACKGROUND[p][1](r): f.append("F9_engineered_background:" + BACKGROUND[p][0])
    if r.variant_aa == "A" and any(p in BULK for p in t): f.append("F10_bulk_Ala_scan:" + "/".join(sorted({BULK[p] for p in t if p in BULK})))
    if re.search(r"^(RNS|EMG|Video-EEG)", str(r.technique), re.I): f.append("F8_clinical_technique_only")
    fl.append(f)
df["flags"] = [";".join(f) for f in fl]
df["n_flags"] = [len(f) for f in fl]
# verifier results
vp = HERE / "verdict_table.csv"
if vp.exists():
    vt = pd.read_csv(vp); df["verifier_status"] = df.index.map(dict(zip(vt.row, vt.status))); df["verifier_quote"] = df.index.map(dict(zip(vt.row, vt.quote)))
cols = ["flags", "species", "subunit", "original_position", "position", "wildtype_aa", "variant_aa", "effect", "technique", "pathology", "pmid", "doi", "entry_by", "mapping_status"] + (["verifier_status", "verifier_quote"] if vp.exists() else [])
out = df[df.n_flags > 0][cols].rename(columns={"pmid": "Reference(PMID)", "doi": "DOI"})
summ = pd.Series([x.split(":")[0].split("(")[0] for f in fl for x in f]).value_counts().rename_axis("flag").reset_index(name="rows")
TAG = "v3" if VER == "plus3" else VER
OUT = REPO / f"datacheck/output/{TAG}_row_flags.xlsx"
with pd.ExcelWriter(OUT) as w:
    summ.to_excel(w, "summary", index=False); out.to_excel(w, "flagged_rows", index=False)
    pd.DataFrame([(k, v) for k, v in BOGUS and [(b, T.get(b, ["?"])[0]) for b in sorted(BOGUS)]], columns=["PMID", "actual PubMed title"]).to_excel(w, "bogus_pmids", index=False)
from openpyxl import load_workbook
from openpyxl.styles import Font
wb = load_workbook(OUT)
for ws in wb.worksheets:
    hdr = {c.value: c.column for c in ws[1]}
    for name in ("Reference(PMID)", "PMID", "DOI"):
        if name not in hdr: continue
        for rr in range(2, ws.max_row + 1):
            c = ws.cell(rr, hdr[name]); v = str(c.value or "").strip()
            if not v or v == "nan": continue
            first = v.replace("https://doi.org/", "").split(";")[0].strip()
            c.hyperlink = ("https://doi.org/" + first) if name == "DOI" else ("https://pubmed.ncbi.nlm.nih.gov/" + first + "/"); c.font = Font(color="0563C1", underline="single")
wb.save(OUT)
print(summ.to_string(index=False)); print("rows with >=1 flag:", int((df.n_flags > 0).sum()), "of", len(df))
df[["flags"]].to_pickle(HERE / f"flags_{VER}.pkl") if False else None
df.assign(row=df.index)[["row", "species", "subunit", "position", "wildtype_aa", "variant_aa", "effect", "pmid", "flags"]].to_csv(REPO / f"datacheck/output/{VER}_flag_by_row.csv", index=False)
