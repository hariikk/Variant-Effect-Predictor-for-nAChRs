# -*- coding: utf-8 -*-
"""Score unseen wide-search hits for 'human/rodent nAChR substitution + functional readout' likelihood. -> results/discovery/wide/scored.csv
python scripts/score_wide.py"""
import json, re, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; W = ROOT / "results/discovery/wide"
rows = {}
for f in W.glob("*.json"):
    for x in json.load(open(f, encoding="utf-8")):
        if x["pmid"]: rows.setdefault(x["pmid"], dict(x, fams=set()))["fams"].add(f.stem)
df = pd.DataFrame(rows.values()); df["fams"] = df.fams.apply(lambda s: ";".join(sorted(s)))
seen = set(json.load(open(ROOT / "results/discovery/seen_pmids.json"))); df["seen"] = df.pmid.isin(seen)
SUB = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b|\b(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\d{2,4}(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\b|\bp\.\(?[A-Z][a-z]{2}\d+")
FUNC = re.compile(r"oocyte|patch[- ]clamp|whole[- ]cell|two[- ]electrode|voltage[- ]clamp|electrophysiolog|EC\s?50|single[- ]channel|loss[- ]of[- ]function|gain[- ]of[- ]function|slow[- ]channel|fast[- ]channel|desensiti|gating|current|calcium imaging|ion flux|efflux", re.I)
NACHR = re.compile(r"nicotinic|nAChR|acetylcholine receptor|CHRN[ABDEG]\d*|alpha\s?\d|α\d|muscle-type|\bAChR\b", re.I)
SUBUNIT = re.compile(r"(α|alpha)\s?(1|2|3|4|5|6|7|9|10)\b|(β|beta)\s?(1|2|3|4)\b|CHRN[ABDEG]\d*|\b(δ|ε|γ|delta|epsilon|gamma)\b[- ]?subunit", re.I)
BAD = re.compile(r"insect|aphid|whitefly|Drosophila|nematode|Caenorhabditis|C\. elegans|honeybee|mosquito|planthopper|Haemonchus|Torpedo|Tetronarce|fish|zebrafish|plant|neonicotinoid|imidacloprid|spinosad|helminth|Lymnaea|Aplysia|Xenopus laevis tadpole", re.I)
MUT = re.compile(r"mutation|mutant|variant|substitution|polymorphism|missense|point mutation|mutagenesis", re.I)
out = []
for r in df.itertuples():
    blob = f"{r.title} {r.abstract or ''}"; n_sub = len(set(SUB.findall(blob)))
    s = 0
    s += 3 if n_sub >= 1 else 0
    s += 2 if n_sub >= 3 else 0
    s += 2 if n_sub >= 6 else 0
    s += 2 if FUNC.search(blob) else 0
    s += 2 if NACHR.search(blob) else 0
    s += 1 if SUBUNIT.search(blob) else 0
    s += 1 if MUT.search(blob) else 0
    s -= 4 if BAD.search(blob) else 0
    s -= 3 if "Review" in (r.types or "") else 0
    out.append((r.pmid, s, n_sub))
sc = pd.DataFrame(out, columns=["pmid", "score", "n_sub"]); df = df.merge(sc, on="pmid")
df.drop(columns=["abstract"]).to_csv(W / "scored_meta.csv", index=False)
df.to_pickle(W / "scored.pkl")
u = df[~df.seen].sort_values("score", ascending=False)
print("total", len(df), "unseen", len(u)); print(u.score.value_counts().sort_index(ascending=False).head(12))
