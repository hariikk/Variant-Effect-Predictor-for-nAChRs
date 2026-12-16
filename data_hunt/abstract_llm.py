"""Overnight abstract miner: local Ollama (qwen2.5:7b, ~5 GB at num_ctx 4096) reads candidate abstracts and proposes (variant, effect, verbatim quote).
Candidates only -> data_hunt/staging/abstract_llm.csv  (resumable by PMID; REVIEW BY HAND before any use).
python -I -X utf8 data_hunt/abstract_llm.py [--limit N] [--src candidates_pubmed.csv]"""
import sys, re, json, time, argparse
from pathlib import Path
import requests, pandas as pd
HERE = Path(__file__).resolve().parent
MODEL = "qwen2.5:7b-instruct"; OLLAMA = "http://localhost:11434"
OUT = HERE / "staging" / "abstract_llm.csv"; OUT.parent.mkdir(exist_ok=True)
AA1 = "ARNDCQEGHILKMFPSTWYV"; A3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"
M3 = dict(zip(A3.split("|"), AA1))
T1 = re.compile(rf"(?<![A-Za-z0-9])([{AA1}])(\d{{1,4}})([{AA1}])(?![A-Za-z0-9])"); T3 = re.compile(rf"(?<![A-Za-z])({A3})-?(\d{{1,4}})-?({A3})(?![a-z])")
NIC = re.compile(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*|myasthen|nocturnal frontal", re.I)
EXCL = re.compile(r"conotoxin|insecticid|spinosad|neonicotinoid|mosquito|aphid|honey ?bee|PDE6|CNGA|CNGB|snake|venom|glycine receptor|5-HT3|\breview\b", re.I)
RULES = ("GOF = gain of function (agonist sensitivity increased/EC50 lower, desensitization slowed, open probability up, larger or prolonged currents, slow-channel). "
         "LOF = loss of function (current reduced/abolished, non-functional, no surface expression, EC50 raised, gating impaired, fast-channel). "
         "NNE = no net effect (same as wild type, not different). unclear = abstract gives no direction for that variant, or the result is about toxin/drug potency, binding only, or a multi-mutation construct.")
def toks_of(txt):
    t = {}
    for m in T1.finditer(txt):
        w, p, mt = m.groups()
        if w != mt and 3 < int(p) < 800: t[f"{w}{p}{mt}"] = 1
    for m in T3.finditer(txt):
        w, p, mt = M3[m.group(1)], int(m.group(2)), M3[m.group(3)]
        if w != mt and int(p) < 800: t[f"{w}{p}{mt}"] = 1
    return list(t)
def ask(prompt):
    r = requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json", "keep_alive": "10m",
                      "options": {"num_ctx": 4096, "num_predict": 900, "temperature": 0.0, "num_thread": 6}}, timeout=900)
    return r.json().get("response", "")
norm = lambda s: re.sub(r"[\s ]+", " ", s).lower()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--src", default="candidates_pubmed.csv"); ap.add_argument("--out", default="abstract_llm.csv"); a = ap.parse_args()
    global OUT; OUT = HERE / "staging" / a.out
    c = pd.read_csv(HERE / a.src, dtype=str).fillna("")
    c["n"] = c.n_variant_tokens.astype(int) if "n_variant_tokens" in c else 1; c["score"] = c.score.astype(int) if "score" in c else 0
    c = c[(c.n > 0) & (c.n <= 25)]
    c = c[c.apply(lambda r: bool(NIC.search(r.title + " " + r.abstract)) and not EXCL.search(r.title), axis=1)].sort_values("score", ascending=False)
    done = set(pd.read_csv(OUT, dtype=str).pmid) if OUT.exists() else set()
    todo = c[~c.pmid.isin(done)]
    if a.limit: todo = todo.head(a.limit)
    print(len(c), "eligible abstracts;", len(todo), "to do", flush=True)
    for r in todo.itertuples():
        txt = r.title + ". " + r.abstract; toks = toks_of(txt)[:12]
        if not toks:
            pd.DataFrame([{"pmid": r.pmid, "token": "", "effect": "none"}]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False); continue
        prompt = (f"You read a nicotinic acetylcholine receptor (nAChR) abstract and report the functional effect of each point mutation.\n{RULES}\n\nTITLE: {r.title}\nABSTRACT: {r.abstract[:2600]}\n\n"
                  f"Candidate mutations (wildtype residue, number, new residue): {', '.join(toks)}\n"
                  'For each, give: "gene" (CHRNA1..CHRNA10, CHRNB1..4, CHRND, CHRNE, CHRNG, or "other" if not an nAChR subunit residue), "species" (human, mouse, rat, chicken, torpedo, other, unknown), '
                  '"effect" (GOF, LOF, NNE, unclear), "quote" (<=30 words copied VERBATIM from the abstract that supports the effect, else ""), "single" (true if a single point mutant on its own).\n'
                  'Return ONE JSON object {"<token>": {"gene":..,"species":..,"effect":..,"quote":..,"single":..}, ...}')
        try:
            raw = ask(prompt); js = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception as e:
            print("  LLM err", r.pmid, repr(e)[:80], flush=True); time.sleep(5); js = None
        if js is None: continue
        rows = []
        for t in toks:
            v = js.get(t, {}) if isinstance(js, dict) else {}; q = str(v.get("quote", "") or "")
            rows.append({"pmid": r.pmid, "pmcid": r.pmcid, "doi": r.doi, "year": r.year, "title": r.title[:110], "token": t, "gene": v.get("gene"), "species": v.get("species"), "single": v.get("single"),
                         "effect": v.get("effect"), "quote_verified": bool(q) and norm(q)[:45] in norm(txt), "quote": q})
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        lab = sum(1 for x in rows if x["effect"] in ("GOF", "LOF", "NNE") and x["quote_verified"])
        print(f"{r.pmid} {len(toks)} toks, {lab} labelled+verified", flush=True)
if __name__ == "__main__": main()
