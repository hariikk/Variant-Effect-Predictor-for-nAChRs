"""Discovery: PMC full-text esearch with many nAChR/mutation queries -> candidate PMCIDs NOT already in the ledger (data_hunt/papers_ledger.csv).
Writes data_hunt/candidates_pmc.csv (pmcid, n_queries_hit, queries).   python -I data_hunt/discover_pmc.py"""
import requests, time, re, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
led = pd.read_csv(HERE / "papers_ledger.csv", dtype=str).fillna("")
seen_pmc = set(led.pmcid[led.pmcid != ""]); seen_pmid = set(led.pmid[led.pmid != ""])
def esearch(term, retmax=10000):
    for t in range(4):
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params={"db": "pmc", "term": term, "retmax": retmax, "retmode": "json", "tool": "vep-nachr-hunt"}, timeout=90)
            j = r.json()["esearchresult"]; return ["PMC" + i for i in j.get("idlist", [])]
        except Exception: time.sleep(3 * (t + 1))
    return []
MUT = '(mutant* OR mutation* OR variant* OR substitution* OR "point mutation")'
FUNC = '(EC50 OR "gain-of-function" OR "loss-of-function" OR "gain of function" OR "loss of function" OR desensitization OR "single-channel" OR "open probability" OR "peak current" OR "ACh-evoked" OR "agonist-evoked" OR "concentration-response")'
GENES = {"CHRNA1": '(CHRNA1 OR "alpha1 subunit" OR "α1 subunit" OR "muscle nicotinic" OR "muscle AChR")', "CHRNA2": '(CHRNA2 OR "α2 nicotinic" OR "alpha2 nicotinic")', "CHRNA3": '(CHRNA3 OR "α3β4" OR "alpha3beta4" OR "α3β2")',
         "CHRNA4": '(CHRNA4 OR "α4β2" OR "alpha4beta2" OR ADNFLE)', "CHRNA5": '(CHRNA5 OR "α5 nicotinic" OR "alpha5 nicotinic")', "CHRNA6": '(CHRNA6 OR "α6β2" OR "alpha6beta2")', "CHRNA7": '(CHRNA7 OR "α7 nicotinic" OR "alpha7 nicotinic" OR "α7 nAChR" OR "alpha7 nAChR")',
         "CHRNA9": '(CHRNA9 OR "α9α10" OR "alpha9alpha10" OR "α9 nicotinic")', "CHRNA10": '(CHRNA10 OR "α10 nicotinic")', "CHRNB1": '(CHRNB1 OR "β1 subunit" OR "beta1 subunit" AND acetylcholine)', "CHRNB2": '(CHRNB2 OR "β2 subunit" AND nicotinic)',
         "CHRNB3": '(CHRNB3 OR "β3 subunit" AND nicotinic)', "CHRNB4": '(CHRNB4 OR "β4 subunit" AND nicotinic)', "CHRND": '(CHRND OR "δ subunit" AND acetylcholine receptor)', "CHRNE": '(CHRNE OR "ε subunit" AND acetylcholine receptor OR "epsilon subunit" AND acetylcholine receptor)', "CHRNG": '(CHRNG OR "γ subunit" AND acetylcholine receptor OR "fetal AChR")'}
extra = {"cms": f'("congenital myasthenic syndrome" OR "slow-channel" OR "fast-channel") AND {MUT}', "adnfle": f'(ADNFLE OR "nocturnal frontal lobe epilepsy" OR "sleep-related hypermotor epilepsy") AND {MUT} AND (nicotinic OR CHRNA4 OR CHRNB2 OR CHRNA2)',
         "knockin": '("knock-in" OR knockin OR "transgenic mice") AND nicotinic AND (mutation OR "point mutation" OR "hypersensitive" OR "L9\'A" OR "L9\'S")', "ala_scan": f'nicotinic AND ("alanine scan*" OR "alanine-scanning" OR "cysteine scan*" OR "site-directed mutagenesis") AND {FUNC}',
         "binding_loops": f'nicotinic AND ("loop C" OR "loop F" OR "loop A" OR "Cys-loop" OR "M2-M3" OR "pore-lining" OR "9\' " OR "L9") AND {MUT} AND {FUNC}', "drug": f'nicotinic AND ("positive allosteric modulator" OR PNU-120596 OR "binding site") AND {MUT} AND {FUNC}',
         "disease": f'nicotinic AND (schizophrenia OR "nicotine dependence" OR "lung cancer" OR "autism" OR "epilepsy" OR "deafness" OR "hearing") AND {MUT} AND {FUNC}'}
hits = {}
def run(name, term):
    ids = esearch(term); new = [i for i in ids if i not in seen_pmc]
    for i in new: hits.setdefault(i, set()).add(name)
    print(f"{name:14s} total {len(ids):5d}  new-vs-ledger {len(new):5d}", flush=True); time.sleep(0.4)
for g, t in GENES.items(): run(g, f'{t} AND {MUT} AND {FUNC}')
for n, t in extra.items(): run(n, t)
out = pd.DataFrame([{"pmcid": k, "n_queries": len(v), "queries": ";".join(sorted(v))} for k, v in hits.items()]).sort_values("n_queries", ascending=False)
out.to_csv(HERE / "candidates_pmc.csv", index=False); print("candidates not in ledger:", len(out))
