"""LLM-assisted row extraction for the data hunt (local Ollama, qwen2.5:7b). For each paper: find point-mutation tokens in functional context (text + table rows), send excerpts,
get {gene, species, effect, single_point_mutant, quote}; the verbatim quote is checked against the excerpt. Output: data_hunt/extracted/<pmcid>.csv  (REVIEW BY HAND before use).
python -I -X utf8 data_hunt/extract_rows.py PMC1234567 [PMC...]   |   --top N  (top-N papers of scan_results.csv not yet extracted)"""
import sys, re, json, time, argparse
from pathlib import Path
import requests, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / "datacheck" / "verify_v3"))
import vlib
XML = REPO / "VEP Nachr2/data/raw/literature/xml"; OUTD = HERE / "extracted"; OUTD.mkdir(exist_ok=True)
MODEL = "qwen2.5:7b-instruct"; OLLAMA = "http://localhost:11434"
AA1 = "ARNDCQEGHILKMFPSTWYV"; A3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"
M3 = dict(zip(A3.split("|"), AA1))
T1 = re.compile(rf"(?<![A-Za-z0-9])([{AA1}])(\d{{1,4}})([{AA1}])(?![A-Za-z0-9])"); T3 = re.compile(rf"(?<![A-Za-z])({A3})-?(\d{{1,4}})-?({A3})(?![a-z])")
FUNC = re.compile(r"EC50|IC50|Imax|peak current|current|desensiti|gating|open probability|single.channel|dose.response|concentration.response|gain.of.function|loss.of.function|slow.channel|fast.channel|wild.type|\bWT\b|no current|non.?functional|fold|potentia|sensitiv|expressed|expression", re.I)
RULES = ("LABEL RULES: GOF = gain of function: agonist sensitivity increased (EC50 lower), desensitization slowed, open probability / gating increased, larger or prolonged currents, slow-channel phenotype. "
         "LOF = loss of function: current reduced or abolished ('no current', non-functional, no surface expression), EC50 clearly increased (>=3x), gating impaired, fast-channel phenotype. "
         "NNE = no net effect: same as wild type / not significantly different / tolerated. 'unclear' if the excerpt gives no direction. If a statement is only about a toxin/drug potency or about a multi-mutation construct, say so in note and use unclear.")
def tokens_in(chunks):
    toks = {}
    for k, s in enumerate(chunks):
        is_tab = " | " in s and bool(re.search(r"\d+\.\d+|\d+\s?±", s))
        if not (FUNC.search(s) or is_tab): continue
        for m in T1.finditer(s):
            w, p, mt = m.groups()
            if w != mt and 3 < int(p) < 800: toks.setdefault((w, int(p), mt), []).append((k, m.start()))
        for m in T3.finditer(s):
            w, p, mt = M3[m.group(1)], int(m.group(2)), M3[m.group(3)]
            if w != mt and int(p) < 800: toks.setdefault((w, int(p), mt), []).append((k, m.start()))
    return toks
def ask(prompt):
    r = requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json", "options": {"num_ctx": 6144, "num_predict": 1100, "temperature": 0.0}}, timeout=900)
    return r.json().get("response", "")
norm = lambda s: re.sub(r"[\s\u00a0]+", " ", s).lower()
def extract(pmcid, maxtok=60):
    title, abs_, ch, src = vlib.load_chunks(pmcid)
    if not ch: print("no text for", pmcid); return None
    toks = tokens_in(ch); items = sorted(toks.items(), key=lambda kv: -len(kv[1]))[:maxtok]
    rows = []
    for b in range(0, len(items), 6):
        batch = items[b:b + 6]; blocks = []; meta = {}
        for j, ((w, p, m), occ) in enumerate(batch):
            ex = []
            for k, st in occ[:2]:
                s = ch[k]; a = max(0, st - 200); ex.append(s[a:a + 420])
            rid = f"T{j+1}"; blocks.append(f"{rid}: {w}{p}{m}\n" + "\n".join(f"  excerpt {i+1}: {e}" for i, e in enumerate(ex))); meta[rid] = ((w, p, m), ex)
        prompt = (f"You extract point-mutation results from a nicotinic acetylcholine receptor (nAChR) paper.\nTITLE: {title}\nABSTRACT: {abs_[:1300]}\n\n{RULES}\n\n"
                  "For each token below (a candidate point mutation written as wildtype residue, number, new residue), read the excerpts and report: \"gene\" (CHRNA1..CHRNA10, CHRNB1..4, CHRND, CHRNE, CHRNG or \"other\" if it is NOT an nAChR subunit residue), "
                  "\"species\" (human, mouse, rat, chicken, torpedo, other, unknown), \"single_point_mutant\" (true/false/null), \"effect\" (GOF, LOF, NNE, unclear), \"quote\" (<=30 words copied VERBATIM from an excerpt supporting the effect, else \"\"), \"note\" (<=15 words).\n\n"
                  + "\n".join(blocks) + '\n\nReturn ONE JSON object {"T1": {"gene":...,"species":...,"single_point_mutant":...,"effect":...,"quote":...,"note":...}, ...}')
        try:
            raw = ask(prompt); js = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception as e:
            js = {}; print("  LLM error", e, flush=True)
        for rid, ((w, p, m), ex) in meta.items():
            v = js.get(rid, {}) if isinstance(js, dict) else {}; q = str(v.get("quote", "") or "")
            rows.append({"pmcid": pmcid, "token": f"{w}{p}{m}", "wt": w, "pos": p, "mt": m, "gene": v.get("gene"), "species": v.get("species"), "single": v.get("single_point_mutant"), "effect": v.get("effect"),
                         "quote_verified": bool(q) and any(norm(q)[:50] in norm(e) for e in ex), "quote": q, "note": v.get("note", ""), "excerpt": ex[0][:300] if ex else ""})
    df = pd.DataFrame(rows, columns=["pmcid", "token", "wt", "pos", "mt", "gene", "species", "single", "effect", "quote_verified", "quote", "note", "excerpt"]) if not rows else pd.DataFrame(rows)
    df.insert(1, "title", title[:120]); df.to_csv(OUTD / f"{pmcid}.csv", index=False); return df
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pmcids", nargs="*"); ap.add_argument("--top", type=int, default=0); a = ap.parse_args()
    ids = list(a.pmcids)
    if a.top:
        s = pd.read_csv(HERE / "scan_results.csv", dtype=str).fillna(""); s["n_tokens"] = s.n_tokens.astype(int)
        done = {p.stem for p in OUTD.glob("*.csv")}
        ids += [p for p in s[s.n_tokens >= 3].sort_values("n_tokens", ascending=False).pmcid if p not in done][:a.top]
    for p in ids:
        t0 = time.time(); d = extract(p)
        if d is not None: print(f"{p}: {len(d)} tokens, {int(d.quote_verified.sum())} quote-verified, {(d.effect.isin(['GOF','LOF','NNE'])).sum()} labelled  [{time.time()-t0:.0f}s]", flush=True)
