# -*- coding: utf-8 -*-
"""Wide literature net for nAChR missense variants with functional readouts (Europe PMC, many query families).
Writes results/discovery/wide/hits.csv (one row per PMID; abstract kept).  python scripts/wide_search.py"""
import json, re, sys, time
from pathlib import Path
import pandas as pd, requests
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/discovery/wide"; OUT.mkdir(parents=True, exist_ok=True)
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
NACHR = '(nicotinic OR nAChR OR nAChRs OR "acetylcholine receptor" OR "acetylcholine receptors" OR CHRNA1 OR CHRNA2 OR CHRNA3 OR CHRNA4 OR CHRNA5 OR CHRNA6 OR CHRNA7 OR CHRNA9 OR CHRNA10 OR CHRNB1 OR CHRNB2 OR CHRNB3 OR CHRNB4 OR CHRND OR CHRNE OR CHRNG OR "alpha7" OR "alpha4beta2" OR "alpha3beta4" OR "alpha9alpha10")'
MUT = '(mutation OR mutations OR mutant OR mutants OR mutagenesis OR variant OR variants OR substitution OR substitutions OR polymorphism OR missense OR "point mutation")'
FUNC = '(oocyte OR oocytes OR "patch clamp" OR "patch-clamp" OR "whole-cell" OR "two-electrode" OR electrophysiology OR electrophysiological OR EC50 OR "single-channel" OR "loss of function" OR "gain of function" OR "loss-of-function" OR "gain-of-function" OR "slow-channel" OR "fast-channel" OR desensitization OR gating OR "dose-response" OR "concentration-response" OR "calcium imaging" OR "ion flux" OR "binding affinity")'
FAMILIES = {
 "core": f"{NACHR} AND {MUT} AND {FUNC}",
 "mutagenesis_pore": f'{NACHR} AND ("site-directed mutagenesis" OR "alanine scanning" OR "cysteine scanning" OR "substituted cysteine" OR "chimera" OR "M2" OR "pore-lining" OR "9\' " OR "channel gate") AND {FUNC}',
 "binding_site": f'{NACHR} AND ("binding site" OR "loop C" OR "aromatic box" OR "agonist binding" OR "allosteric modulator" OR "positive allosteric" OR "PAM" OR "orthosteric") AND {MUT} AND {FUNC}',
 "cms": '("congenital myasthenic" OR "myasthenic syndrome" OR "slow-channel" OR "fast-channel" OR "AChR deficiency" OR "multiple pterygium" OR "arthrogryposis") AND (acetylcholine receptor OR CHRNA1 OR CHRNB1 OR CHRND OR CHRNE OR CHRNG) AND (mutation OR variant OR missense)',
 "epilepsy": '(ADNFLE OR "nocturnal frontal lobe epilepsy" OR "sleep-related hypermotor" OR epilepsy) AND (CHRNA4 OR CHRNB2 OR CHRNA2 OR nicotinic) AND (mutation OR variant OR missense) AND (function OR electrophysiology OR oocyte OR EC50 OR current)',
 "addiction_gwas": '(nicotine dependence OR smoking OR CHRNA5 OR CHRNA3 OR CHRNB4 OR CHRNB3 OR CHRNA6) AND (variant OR polymorphism OR missense) AND (function OR functional OR electrophysiology OR oocyte OR "ACh-evoked" OR current)',
 "alpha7_neuro": '(CHRNA7 OR "alpha7" OR "α7") AND (nicotinic) AND (variant OR mutation OR mutant OR missense) AND (function OR current OR oocyte OR EC50 OR patch)',
 "alpha9_10_cochlea": '(CHRNA9 OR CHRNA10 OR "alpha9alpha10" OR "α9α10") AND (mutation OR mutant OR variant OR polymorphism) AND (oocyte OR current OR EC50 OR function)',
 "toxins_receptor_mutants": f'{NACHR} AND (conotoxin OR bungarotoxin OR "alpha-neurotoxin" OR epibatidine OR nicotine OR varenicline OR cytisine OR strychnine OR "agonist efficacy") AND (mutant OR mutation OR "mutated receptors" OR "mutant receptors") AND {FUNC}',
 "structure_function": f'{NACHR} AND ("structure-function" OR "cryo-EM" OR "crystal structure" OR "molecular dynamics" OR "AChBP") AND (mutant OR mutation OR mutagenesis) AND {FUNC}',
 "ric3_chaperone_assembly": f'{NACHR} AND (assembly OR trafficking OR "surface expression" OR "RIC3" OR "NACHO" OR "TMEM35") AND (mutant OR mutation OR variant) AND {FUNC}',
 "muscle_embryonic": f'("muscle nicotinic" OR "muscle-type" OR "embryonic" OR "adult-type" OR "neuromuscular junction") AND ("acetylcholine receptor") AND {MUT} AND {FUNC}',
}
def run(q, name):
    f = OUT / f"{name}.json"
    if f.exists(): return json.loads(f.read_text(encoding="utf-8"))
    cur, res = "*", []
    while True:
        for t in range(4):
            try:
                r = requests.get(EPMC, params={"query": q + " AND SRC:MED", "format": "json", "resultType": "core", "pageSize": 1000, "cursorMark": cur}, timeout=180).json(); break
            except Exception as e:
                time.sleep(5 * (t + 1)); r = None
        if not r: break
        for x in r.get("resultList", {}).get("result", []):
            res.append(dict(pmid=x.get("pmid"), pmcid=x.get("pmcid"), doi=x.get("doi"), title=x.get("title"), year=x.get("pubYear"),
                            journal=(x.get("journalInfo") or {}).get("journal", {}).get("title"), abstract=x.get("abstractText"),
                            oa=x.get("isOpenAccess"), types=";".join((x.get("pubTypeList") or {}).get("pubType", []))))
        nxt = r.get("nextCursorMark")
        print(f"  {name}: {len(res)}/{r.get('hitCount')}", flush=True)
        if not nxt or nxt == cur or len(res) >= int(r.get("hitCount", 0)): break
        cur = nxt
    f.write_text(json.dumps(res), encoding="utf-8"); return res
allr = {}
for n, q in FAMILIES.items():
    res = run(q, n); print(n, len(res), flush=True)
    for x in res:
        if x["pmid"]: allr.setdefault(x["pmid"], dict(x, fams=set()))["fams"].add(n)
df = pd.DataFrame(allr.values()); df["fams"] = df.fams.apply(lambda s: ";".join(sorted(s)))
seen = set(json.load(open(ROOT / "results/discovery/seen_pmids.json")))
df["seen"] = df.pmid.isin(seen); df.to_csv(OUT / "hits.csv", index=False)
print("unique", len(df), "unseen", int((~df.seen).sum()))
