"""Step 5: HARSH re-verification of the training table with a local Ollama model.
Differences from 02_verify.py (blind, lenient):
  * ADVERSARIAL claim framing: the model is told the database label and must try to REFUTE it; it has to answer one of
    SUPPORTED / CONTRADICTED / NOT_STATED / COMPOUND_ONLY and give a numeric or explicit verbatim quote.
  * A verdict only COUNTS when the quote is found verbatim in the paper text AND the quote names the variant or a number
    (fold change, EC50, %, p-value) or an explicit effect word. Otherwise it is downgraded to NOT_STATED.
  * One row per call, up to 4 excerpts of 700 chars, abstract + table caption context.
  * PLANTED-ERROR CONTROLS: for each real row a second call with a deliberately WRONG label (rotated) measures how often the
    checker catches an injected error (sensitivity) and how often it wrongly refutes a true label (false-alarm rate).
Resumable. Output: datacheck/verify_v3/harsh_verdicts.jsonl.   python -X utf8 datacheck/verify_v3/05_harsh.py [--limit N] [--no-controls]"""
import sys, json, re, argparse, warnings, random
warnings.filterwarnings("ignore")
from pathlib import Path
import requests
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "VEP Nachr2")); sys.path.insert(0, str(HERE))
import vep_nachr2.data.loader as L, vlib
sys.stdout.reconfigure(encoding="utf-8")
MODEL = "qwen2.5:7b-instruct"; OLLAMA = "http://localhost:11434"
XML = REPO / "VEP Nachr2/data/raw/literature/xml"; OUT = HERE / "harsh_verdicts.jsonl"
GN = {"CHRNA1": "α1", "CHRNA2": "α2", "CHRNA3": "α3", "CHRNA4": "α4", "CHRNA5": "α5", "CHRNA6": "α6", "CHRNA7": "α7", "CHRNA9": "α9", "CHRNA10": "α10", "CHRNB1": "β1", "CHRNB2": "β2", "CHRNB3": "β3", "CHRNB4": "β4", "CHRND": "δ", "CHRNE": "ε", "CHRNG": "γ"}
FULL = {"GOF": "GOF (gain of function: lower EC50 / higher agonist sensitivity, slower desensitisation, higher open probability or larger/longer currents, slow-channel)",
        "LOF": "LOF (loss of function: reduced or abolished current, higher EC50, impaired gating, fast-channel)",
        "NNE": "NNE (no net effect: wild-type-like, not significantly different)"}
SHORT = {"GOF": "GOF", "LOF": "LOF", "No net effect": "NNE"}
ROT = {"GOF": "LOF", "LOF": "NNE", "NNE": "GOF"}
EFFECT_WORDS = re.compile(r"(increas|decreas|reduc|abolish|no current|non-?functional|gain|loss|wild[- ]?type|similar|unchang|not significant|n\.?s\.?|EC50|fold|%|slow|fast|enhanc|impair|shift|desensiti|open)", re.I)
HAS_NUM = re.compile(r"\d")

def norm(s): return re.sub(r"[\s ]+", " ", s).lower()

def excerpt(chunk, rx_list, width=700):
    for rx in rx_list:
        m = rx.search(chunk)
        if m:
            a = max(0, m.start() - width // 3); return chunk[a:a + width]
    return chunk[:width]

def ask(prompt):
    r = requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json",
                      "options": {"num_ctx": 6144, "num_predict": 400, "temperature": 0.0}}, timeout=900)
    return r.json().get("response", "")

def prompt_for(title, abs_, shown, claim, ex):
    return (f"You are a HOSTILE peer reviewer checking a nicotinic receptor mutation database. Your job is to REFUTE the database entry if the paper does not clearly support it. "
            f"Do not give the benefit of the doubt.\nPAPER: {title}\nABSTRACT: {abs_[:1200]}\n\n"
            f"DATABASE CLAIM: for the single point mutant {shown} the paper reports: {FULL[claim]}.\n\n"
            "EXCERPTS (tables are 'cell | cell'):\n" + "\n".join(f"[{k+1}] {e}" for k, e in enumerate(ex)) +
            "\n\nRules:\n- Look only at THIS exact substitution (right residue AND right subunit). Other mutants, other subunits, double mutants and wild-type rows do not count.\n"
            "- SUPPORTED only if an excerpt shows this exact mutant with a result that fits the claimed class. Quote the sentence or table row (with numbers).\n"
            "- CONTRADICTED if an excerpt shows this exact mutant behaving as a different class (give the quote).\n"
            "- COMPOUND_ONLY if the mutation appears only combined with other mutations or in a chimera.\n"
            "- NOT_STATED if the excerpts do not report an effect for this exact mutant.\n"
            "- A mutant with a function change of 1.5-3 fold is ambiguous: answer NOT_STATED.\n"
            'Return JSON: {"verdict":"SUPPORTED|CONTRADICTED|COMPOUND_ONLY|NOT_STATED","paper_class":"GOF|LOF|NNE|unknown","quote":"<=35 words copied verbatim","reason":"<=20 words"}')

def build(df, mp):
    tasks = []; cache = {}
    for i, r in df.iterrows():
        toks = L._pmid_tokens(r.pmid)
        try: op = int(float(r.original_position))
        except Exception: op = None
        cand = []
        for t in toks:
            pm = mp.get(t, {}).get("pmcid")
            if not pm: continue
            if pm not in cache:
                try: cache[pm] = vlib.load_chunks(pm)
                except Exception: cache[pm] = ("", "", [], "none")
            title, abs_, ch = cache[pm][:3]
            if not ch: continue
            how, p, idx = vlib.find_variant(ch, r.wildtype_aa, r.variant_aa, [op, int(r.position)])
            if how != "variant": continue
            cand.append((t, pm, p, idx, title, abs_, ch))
        if not cand: continue
        t, pm, p, idx, title, abs_, ch = cand[0]
        rx = vlib.variant_regexes(r.wildtype_aa, p, r.variant_aa)
        ex = [excerpt(ch[k], rx) for k in idx[:4]]
        tasks.append(dict(row=int(i), pmid=t, title=title, abs=abs_, shown=f"{GN.get(r.subunit, r.subunit)} ({r.species}) {r.wildtype_aa}{p}{r.variant_aa}",
                          label=SHORT.get(r.effect, r.effect), ex=ex))
    return tasks

def judge(task, claim):
    try:
        raw = ask(prompt_for(task["title"], task["abs"], task["shown"], claim, task["ex"])); js = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception as e:
        return {"verdict": "ERROR", "err": str(e)[:80]}
    q = str(js.get("quote", "") or ""); nq = norm(q)[:60]
    qok = bool(nq) and any(nq in norm(e) for e in task["ex"])
    strong = qok and (bool(HAS_NUM.search(q)) or bool(EFFECT_WORDS.search(q)))
    v = str(js.get("verdict", "")).upper()
    js["raw_verdict"] = v
    if v in ("SUPPORTED", "CONTRADICTED") and not strong: v = "NOT_STATED"   # downgrade unverifiable verdicts
    js["verdict"] = v; js["quote_verified"] = qok; js["strong"] = strong
    return js

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--no-controls", action="store_true"); ap.add_argument("--table", default="plus3/final_mapped.xlsx"); a = ap.parse_args()
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=a.table)); df = df.reset_index(drop=True)
    mp = json.loads((HERE / "pmid_pmc_map.json").read_text())
    tasks = build(df, mp); print(len(tasks), "rows with a located exact-variant excerpt", flush=True)
    done = set()
    if OUT.exists():
        for ln in OUT.read_text(encoding="utf-8").splitlines():
            try: d = json.loads(ln); done.add((d["row"], d["kind"]))
            except Exception: pass
    if a.limit: tasks = tasks[:a.limit]
    for n, t in enumerate(tasks):
        for kind, claim in [("true", t["label"])] + ([] if a.no_controls else [("planted", ROT[t["label"]])]):
            if (t["row"], kind) in done: continue
            j = judge(t, claim)
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"row": t["row"], "pmid": t["pmid"], "kind": kind, "db_label": t["label"], "claim": claim, "shown": t["shown"], "res": j}, ensure_ascii=False) + "\n")
        if n % 10 == 0: print(f"[{n+1}/{len(tasks)}]", flush=True)

if __name__ == "__main__": main()
