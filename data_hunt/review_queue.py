"""Merge Ollama outputs (extracted/*.csv + staging/abstract_llm*.csv) into ONE hand-review queue: data_hunt/staging/review_queue.csv
keeps rows with effect GOF/LOF/NNE + verified quote + nAChR gene + single point mutant; flags rows already in v3 (same gene, wt, mt, position in either numbering frame).
python -I -X utf8 data_hunt/review_queue.py"""
import sys, glob
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
v3 = pd.concat([pd.read_excel(f) for f in sorted((REPO / "VEP Nachr2/data/raw").glob("plus*/final_mapped.xlsx"))], ignore_index=True)  # union of every table version
SP = {"CHRNA1": 20, "CHRNA2": 26, "CHRNA3": 31, "CHRNA4": 26, "CHRNA5": 22, "CHRNA6": 33, "CHRNA7": 22, "CHRNA9": 22, "CHRNA10": 24, "CHRNB1": 23, "CHRNB2": 25, "CHRNB3": 21, "CHRNB4": 26, "CHRND": 21, "CHRNE": 20, "CHRNG": 22}
have = {}
for r in v3.itertuples():
    g, w, m = r[2], r[5], r[6]
    for pos in (r[4], r[16]):
        p = pd.to_numeric(pos, errors="coerce")
        if pd.notna(p): have.setdefault((g, w, m), set()).add(int(p))
NL = REPO / "VEP Nachr2/data/raw/new_literature"
for f in list(NL.glob("candidates_*.csv")) + list(NL.glob("pending_*.csv")) + list(NL.glob("new_rows_verified*.csv")) + list(NL.glob("manual_rows.csv")):
    try: d = pd.read_csv(f, dtype=str).fillna("")
    except Exception: continue
    if not {"gene", "wt", "mt"} <= set(d.columns): continue
    for r in d.itertuples():
        for pc in ("native_pos", "reported_pos", "pos"):
            if hasattr(r, pc) and str(getattr(r, pc)).strip().isdigit(): have.setdefault((r.gene, r.wt, r.mt), set()).add(int(getattr(r, pc)))
def in_v3(g, w, p, m):
    s = have.get((g, w, m), set()); off = SP.get(g, 0)
    return any(q in s for q in (p, p + off, p - off))
rows = []
for f in glob.glob(str(HERE / "extracted/*.csv")):
    d = pd.read_csv(f, dtype=str).fillna("")
    for r in d.itertuples():
        rows.append({"src": "fulltext:" + r.pmcid, "pmid": "", "pmcid": r.pmcid, "title": r.title, "token": r.token, "gene": r.gene, "species": r.species, "single": r.single, "effect": r.effect, "quote_verified": r.quote_verified, "quote": r.quote, "note": r.note})
for f in glob.glob(str(HERE / "staging/abstract_llm*.csv")):
    d = pd.read_csv(f, dtype=str).fillna("")
    for r in d.itertuples():
        if r.effect == "none": continue
        rows.append({"src": "abstract:" + r.pmid, "pmid": r.pmid, "pmcid": r.pmcid, "title": r.title, "token": r.token, "gene": r.gene, "species": r.species, "single": r.single, "effect": r.effect, "quote_verified": r.quote_verified, "quote": r.quote, "note": ""})
q = pd.DataFrame(rows)
q = q[q.effect.isin(["GOF", "LOF", "NNE"]) & (q.quote_verified.astype(str) == "True") & q.gene.str.startswith("CHRN") & (q.single.astype(str).str.lower() != "false")].copy()
q["wt"] = q.token.str[0]; q["mt"] = q.token.str[-1]; q["pos"] = q.token.str[1:-1].astype(int)
q["in_v3"] = [in_v3(g, w, p, m) for g, w, p, m in zip(q.gene, q.wt, q.pos, q.mt)]
q = q.drop_duplicates(["src", "token", "gene"])
q.to_csv(HERE / "staging/review_queue.csv", index=False)
print(len(q), "rows;", (~q.in_v3).sum(), "not in v3;", q[~q.in_v3].groupby("effect").size().to_dict(), "| papers:", q[~q.in_v3].src.nunique())
