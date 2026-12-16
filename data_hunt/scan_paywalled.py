"""Scan fetched candidate full texts for point-mutation tokens in functional context, validated against the nAChR reference sequences of the subunits the paper is about
(human/mouse/rat, precursor or mature numbering) -> data_hunt/scan_results_paywalled.csv (ranked by n_valid).  python -I -X utf8 data_hunt/scan_candidates.py"""
import sys, re
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / "datacheck" / "verify_v3"))
import vlib
XML = REPO / "VEP Nachr2/data/raw/literature/xml"; REF = REPO / "VEP Nachr2/data/raw/reference_sequences"
SP = {"CHRNA1": 20, "CHRNA2": 26, "CHRNA3": 31, "CHRNA4": 26, "CHRNA5": 22, "CHRNA6": 33, "CHRNA7": 22, "CHRNA9": 22, "CHRNA10": 24, "CHRNB1": 23, "CHRNB2": 25, "CHRNB3": 21, "CHRNB4": 26, "CHRND": 21, "CHRNE": 20, "CHRNG": 22}
def fasta(p):
    return "".join(l.strip() for l in open(p) if not l.startswith(">")) if p.exists() else ""
REFS = {g: [fasta(REF / sp / f"{g}.fasta") for sp in ("human", "mouse", "rat")] for g in SP}
SUBPAT = {"CHRNA1": r"CHRNA1|α\s?1(?!\d)|alpha\s?-?1(?!\d)", "CHRNA2": r"CHRNA2|α\s?2(?!\d)|alpha\s?-?2(?!\d)", "CHRNA3": r"CHRNA3|α\s?3(?!\d)|alpha\s?-?3(?!\d)", "CHRNA4": r"CHRNA4|α\s?4(?!\d)|alpha\s?-?4(?!\d)",
          "CHRNA5": r"CHRNA5|α\s?5(?!\d)|alpha\s?-?5(?!\d)", "CHRNA6": r"CHRNA6|α\s?6(?!\d)|alpha\s?-?6(?!\d)", "CHRNA7": r"CHRNA7|α\s?7(?!\d)|alpha\s?-?7(?!\d)", "CHRNA9": r"CHRNA9|α\s?9(?!\d)|alpha\s?-?9(?!\d)",
          "CHRNA10": r"CHRNA10|α\s?10|alpha\s?-?10", "CHRNB1": r"CHRNB1|β\s?1(?!\d)|beta\s?-?1(?!\d)", "CHRNB2": r"CHRNB2|β\s?2(?!\d)|beta\s?-?2(?!\d)", "CHRNB3": r"CHRNB3|β\s?3(?!\d)|beta\s?-?3(?!\d)", "CHRNB4": r"CHRNB4|β\s?4(?!\d)|beta\s?-?4(?!\d)",
          "CHRND": r"CHRND|δ\s?subunit|delta\s?subunit|αδ|alphadelta", "CHRNE": r"CHRNE|ε\s?subunit|epsilon\s?subunit|αε", "CHRNG": r"CHRNG|γ\s?subunit|gamma\s?subunit|αγ"}
SUBRX = {g: re.compile(p, re.I) for g, p in SUBPAT.items()}
c = pd.read_csv(HERE / "candidates_paywalled_now_pmc.csv", dtype=str).fillna(""); c = c[c.pmcid != ""]
AA1 = "ARNDCQEGHILKMFPSTWYV"; A3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"
T1 = re.compile(rf"(?<![A-Za-z0-9])([{AA1}])(\d{{1,4}})([{AA1}])(?![A-Za-z0-9])"); T3 = re.compile(rf"(?<![A-Za-z])({A3})-?(\d{{1,4}})-?({A3})(?![a-z])")
M3 = dict(zip(A3.split("|"), AA1))
FUNC = re.compile(r"EC50|IC50|Imax|peak current|current amplitude|desensiti|gating|open probability|single.channel|dose.response|concentration.response|gain.of.function|loss.of.function|slow.channel|fast.channel|wild.type|\bWT\b|no current|non.?functional|fold|potentia|sensitiv|expressed|tolerated", re.I)
NIC = re.compile(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*", re.I)
EXCL = re.compile(r"conotoxin|toxin|insecticid|Drosophila|Anopheles|spinosad|neonicotinoid|mosquito|aphid|honey ?bee|nematode|C\. elegans|crystal structure|cryo-?EM|review|PDE6|CNGA|CNGB|snake|venom|peptide analog|GABA|glycine receptor|5-HT3", re.I)
def valid(tok, genes):
    w, p, m = tok
    for g in genes:
        for fr in (0, SP[g]):
            for ref in REFS[g]:
                q = p + fr
                if ref and 1 <= q <= len(ref) and ref[q - 1] == w: return g
    return None
rows = []
for _, r in c.iterrows():
    title, abs_, ch, src = vlib.load_chunks(r.pmcid)
    if not ch: continue
    if not title: title = r.title
    txt = title + " " + abs_ + " " + r.abstract
    if not NIC.search(txt) or EXCL.search(title): continue
    full = " ".join(ch)
    cnt = {g: len(rx.findall(full)) for g, rx in SUBRX.items()}
    genes = [g for g, n in sorted(cnt.items(), key=lambda kv: -kv[1]) if n >= 3][:4]
    if not genes: continue
    toks = {}
    for s in ch:
        is_tab = " | " in s and bool(re.search(r"\d+\.\d+|\d+\s?±", s))
        if not (FUNC.search(s) or is_tab): continue
        for m in T1.finditer(s):
            w, p, mt = m.groups()
            if w != mt and 3 < int(p) < 800: toks[(w, int(p), mt)] = 1
        for m in T3.finditer(s):
            w, p, mt = M3[m.group(1)], int(m.group(2)), M3[m.group(3)]
            if w != mt and int(p) < 800: toks[(w, int(p), mt)] = 1
    ok = {t: valid(t, genes) for t in toks}; nv = sum(1 for v in ok.values() if v)
    rows.append({"pmid": r.pmid, "pmcid": r.pmcid, "year": r.year, "title": r.title[:140], "n_tokens": len(toks), "n_valid": nv, "src": src, "genes": ",".join(f"{g}:{cnt[g]}" for g in genes), "valid_tokens": " ".join(f"{w}{p}{m}" for (w, p, m), g in ok.items() if g)[:300]})
out = pd.DataFrame(rows).sort_values("n_valid", ascending=False); out.to_csv(HERE / "scan_results_paywalled.csv", index=False)
print(len(out), "nAChR papers scanned;", (out.n_valid >= 3).sum(), "with >=3 validated variant tokens;", (out.n_valid >= 6).sum(), "with >=6")
