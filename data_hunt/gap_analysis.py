"""Gap analysis: for every training-table paper with PMC text, list point-mutation tokens (functional context) that validate against the paper's own genes' reference sequences but are NOT rows of the table
-> data_hunt/gap_results.csv.  These are the most promising places to add rows (the paper is already known to be a clean mutational study).   python -I -X utf8 data_hunt/gap_analysis.py"""
import sys, re, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / "VEP Nachr2")); sys.path.insert(0, str(REPO / "datacheck" / "verify_v3"))
import vep_nachr2.data.loader as L, vlib
SP = {"CHRNA1": 20, "CHRNA2": 26, "CHRNA3": 31, "CHRNA4": 26, "CHRNA5": 22, "CHRNA6": 33, "CHRNA7": 22, "CHRNA9": 22, "CHRNA10": 24, "CHRNB1": 23, "CHRNB2": 25, "CHRNB3": 21, "CHRNB4": 26, "CHRND": 21, "CHRNE": 20, "CHRNG": 22}
REF = REPO / "VEP Nachr2/data/raw/reference_sequences"
fa = lambda p: "".join(l.strip() for l in open(p) if not l.startswith(">")) if p.exists() else ""
REFS = {g: [fa(REF / sp / f"{g}.fasta") for sp in ("human", "mouse", "rat")] for g in SP}
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
mp = json.loads((REPO / "datacheck/verify_v3/pmid_pmc_map.json").read_text())
AA1 = "ARNDCQEGHILKMFPSTWYV"; A3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"; M3 = dict(zip(A3.split("|"), AA1))
T1 = re.compile(rf"(?<![A-Za-z0-9])([{AA1}])(\d{{1,4}})([{AA1}])(?![A-Za-z0-9])"); T3 = re.compile(rf"(?<![A-Za-z])({A3})-?(\d{{1,4}})-?({A3})(?![a-z])")
FUNC = re.compile(r"EC50|IC50|Imax|peak current|current|desensiti|gating|open probability|single.channel|dose.response|concentration.response|gain.of.function|loss.of.function|slow.channel|fast.channel|wild.type|\bWT\b|no current|non.?functional|fold|potentia|sensitiv|expressed|tolerated|Keq|burst", re.I)
def valid(tok, genes):
    w, p, m = tok
    for g in genes:
        for fr in (0, SP[g], 32 if g == "CHRNA4" else 0):
            for ref in REFS[g]:
                q = p + fr
                if ref and 1 <= q <= len(ref) and ref[q - 1] == w: return g
    return None
rows = []
for pmid in sorted({t for v in df.pmid for t in L._pmid_tokens(v)}):
    pmc = mp.get(pmid, {}).get("pmcid")
    if not pmc: continue
    title, abs_, ch, src = vlib.load_chunks(pmc)
    if not ch: continue
    sub = df[df.pmid.astype(str).str.contains(pmid)]
    genes = sorted(set(sub.subunit)); have = set()
    for r in sub.itertuples():
        for p in (r.position, pd.to_numeric(r.original_position, errors="coerce")):
            if p == p: have.add((r.wildtype_aa, int(p), r.variant_aa))
    toks = {}
    for k, s in enumerate(ch):
        if not (FUNC.search(s) or " | " in s): continue
        for m in T1.finditer(s):
            w, p, mt = m.groups()
            if w != mt and 3 < int(p) < 800: toks.setdefault((w, int(p), mt), s[max(0, m.start() - 90): m.start() + 170])
        for m in T3.finditer(s):
            w, p, mt = M3[m.group(1)], int(m.group(2)), M3[m.group(3)]
            if w != mt and int(p) < 800: toks.setdefault((w, int(p), mt), s[max(0, m.start() - 90): m.start() + 170])
    miss = {t: ctx for t, ctx in toks.items() if t not in have and valid(t, genes)}
    rows.append({"pmid": pmid, "pmcid": pmc, "src": src, "genes": ",".join(genes), "n_table_rows": len(sub), "n_missing": len(miss), "missing": " ".join(f"{w}{p}{m}" for (w, p, m) in sorted(miss))[:260], "title": title[:90]})
out = pd.DataFrame(rows).sort_values("n_missing", ascending=False); out.to_csv(HERE / "gap_results.csv", index=False)
print(len(out), "table papers with text;", (out.n_missing >= 3).sum(), "with >=3 untabulated validated tokens")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
print(out.head(25)[["pmid", "genes", "n_table_rows", "n_missing", "missing", "title"]].to_string())
