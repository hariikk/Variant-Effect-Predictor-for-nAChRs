"""Abstract-level extraction (all candidates with point-mutation tokens in title/abstract, OA or not): local Ollama returns every explicitly described single-substitution with its stated effect and a
verbatim quote; the quote must occur in the abstract. -> data_hunt/abstract_rows.csv (REVIEW BY HAND; label_basis for accepted rows = 'abstract_only').  python -I -X utf8 data_hunt/extract_abstracts.py [--limit N]"""
import sys, re, json, time, argparse
from pathlib import Path
import requests, pandas as pd
HERE = Path(__file__).resolve().parent
MODEL = "qwen2.5:7b-instruct"; OLLAMA = "http://localhost:11434"
c = pd.read_csv(HERE / "candidates_pubmed.csv", dtype=str).fillna(""); c["n_variant_tokens"] = c.n_variant_tokens.astype(int)
NIC = re.compile(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*|myasthen|nocturnal frontal", re.I)
EXCL = re.compile(r"conotoxin|toxin|insecticid|Drosophila|Anopheles|spinosad|neonicotinoid|mosquito|aphid|honey ?bee|nematode|C\. elegans|PDE6|CNGA|CNGB|snake|venom|GABA|glycine receptor|5-HT3", re.I)
EFF = re.compile(r"increas|decreas|reduc|abolish|enhanc|potentiat|no effect|similar to|unchanged|gain.of.function|loss.of.function|slow.channel|fast.channel|desensiti|hypersensitiv|non.?functional|dramatic|attenuat|impair|prolong|accelerat|shift", re.I)
REV = re.compile(r"review|update|progress|perspective|overview|cohort|meta-analysis", re.I)
c["score"] = c.score.astype(int)
c = c[(c.n_variant_tokens > 0) & (c.n_variant_tokens <= 15) & c.apply(lambda r: bool(NIC.search(r.title + " " + r.abstract)) and not EXCL.search(r.title) and bool(EFF.search(r.abstract)) and not REV.search(r.title), axis=1)].sort_values("score", ascending=False)
out_f = HERE / "abstract_rows.csv"; done = set(pd.read_csv(out_f, dtype=str).pmid) if out_f.exists() else set()
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
todo = [r for r in c.itertuples() if r.pmid not in done]; todo = todo[:a.limit] if a.limit else todo
print(len(c), "abstracts with tokens;", len(todo), "to do", flush=True)
RULES = ("GOF = gain of function (agonist sensitivity increased/EC50 lowered, desensitization slowed, gating/open probability increased, slow-channel, larger currents). LOF = loss of function (current reduced/abolished, EC50 raised, no functional receptors/surface expression, fast-channel). "
         "NNE = no net effect (like wild type). Use 'unclear' when the abstract gives no direction for that variant, or when the effect is only on a drug/toxin potency, or the variant is part of a multi-mutation construct.")
norm = lambda s: re.sub(r"\s+", " ", s).lower()
for n, r in enumerate(todo):
    prompt = (f"Read this abstract of a nicotinic acetylcholine receptor paper and list EVERY single amino-acid substitution it explicitly reports a functional result for.\nTITLE: {r.title}\nABSTRACT: {r.abstract}\n\n{RULES}\n\n"
              'Return ONE JSON object {"variants":[{"gene": "CHRNA1..CHRNA10|CHRNB1..4|CHRND|CHRNE|CHRNG|other", "species": "human|mouse|rat|chicken|other|unknown", "wt": "one-letter", "pos": integer, "mt": "one-letter", "effect": "GOF|LOF|NNE|unclear", "quote": "<=30 words copied verbatim from the abstract"}]}. '
              "Use an empty list if there is none. Convert three-letter codes to one-letter. Do not invent variants.")
    try:
        resp = requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json", "options": {"num_ctx": 3072, "num_predict": 600, "temperature": 0.0}}, timeout=600).json().get("response", "")
        js = json.loads(resp[resp.find("{"): resp.rfind("}") + 1]).get("variants", [])
    except Exception as e:
        js = []; print("err", r.pmid, e, flush=True)
    rows = []
    ab = norm(r.abstract)
    for v in js if isinstance(js, list) else []:
        if not isinstance(v, dict): continue
        q = str(v.get("quote", "") or ""); tok = f"{v.get('wt')}{v.get('pos')}{v.get('mt')}"
        rows.append({"pmid": r.pmid, "pmcid": r.pmcid, "doi": r.doi, "year": r.year, "title": r.title[:110], "gene": v.get("gene"), "species": v.get("species"), "token": tok, "effect": v.get("effect"), "quote_verified": bool(q) and norm(q)[:50] in ab, "quote": q})
    if not rows: rows = [{"pmid": r.pmid, "pmcid": r.pmcid, "doi": r.doi, "year": r.year, "title": r.title[:110], "gene": "", "species": "", "token": "", "effect": "", "quote_verified": False, "quote": ""}]
    pd.DataFrame(rows).to_csv(out_f, mode="a", header=not out_f.exists(), index=False)
    if n % 25 == 0: print(f"{n+1}/{len(todo)}", flush=True)
print("done")

