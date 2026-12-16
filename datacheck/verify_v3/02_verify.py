"""Step 2: verify every row of the v3 training table that has OA full text against that text with a local Ollama model.
For each row the variant is located with regexes (one/three-letter codes, reported and mapped numbering); only the matching excerpts go to the LLM,
which must return the paper's direction of effect plus a VERBATIM quote; the quote is then checked programmatically against the paper (guards against hallucinated evidence).
Resumable: results are appended to datacheck/verify_v3/rows_verdicts.jsonl.   python -I datacheck/verify_v3/02_verify.py [--pmid N] [--limit K]"""
import sys, json, re, time, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import requests
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "VEP Nachr2")); sys.path.insert(0, str(HERE))
import vep_nachr2.data.loader as L, vlib
MODEL = "qwen2.5:7b-instruct"; OLLAMA = "http://localhost:11434"
XML = REPO / "VEP Nachr2/data/raw/literature/xml"
OUT = HERE / "rows_verdicts.jsonl"
GENE_NAMES = {"CHRNA1": "α1", "CHRNA2": "α2", "CHRNA3": "α3", "CHRNA4": "α4", "CHRNA5": "α5", "CHRNA6": "α6", "CHRNA7": "α7", "CHRNA9": "α9", "CHRNA10": "α10", "CHRNB1": "β1", "CHRNB2": "β2", "CHRNB3": "β3", "CHRNB4": "β4", "CHRND": "δ", "CHRNE": "ε", "CHRNG": "γ"}
DEFS = ("LABEL DEFINITIONS. GOF = gain of function: agonist sensitivity increased (lower EC50), desensitization slowed, open probability / gating equilibrium increased, larger or longer currents, "
        "slow-channel syndrome. LOF = loss of function: current reduced or abolished, EC50 increased, gating impaired, fast-channel syndrome, no functional receptors. "
        "NNE = no net effect: behaves like wild type / not significantly different.")

def norm(s): return re.sub(r"[\s\u00a0]+", " ", s).lower()

def excerpt(chunk, rx_list, width=420):
    for rx in rx_list:
        m = rx.search(chunk)
        if m:
            a = max(0, m.start() - width // 2); return chunk[a:a + width + 60]
    return chunk[:width]

def build(df, mp):
    tasks = {}
    cache = {}
    for i, r in df.iterrows():
        toks = L._pmid_tokens(r.pmid)
        try: op = int(float(r.original_position))
        except Exception: op = None
        cand = []
        for t in toks:
            pm = mp.get(t, {}).get("pmcid")
            if not pm or not (XML / f"{pm}.xml").exists(): continue
            if pm not in cache: cache[pm] = vlib.jats_chunks((XML / f"{pm}.xml").read_text(encoding="utf-8"))
            title, abs_, ch = cache[pm]
            if not ch: continue
            how, p, idx = vlib.find_variant(ch, r.wildtype_aa, r.variant_aa, [op, int(r.position)])
            cand.append((0 if how == "variant" else 1 if how == "position_only" else 2, t, pm, how, p, idx, title, abs_, ch))
        if not cand: continue
        cand.sort(key=lambda c: c[0]); k = cand[0]
        tasks.setdefault(k[1], {"pmcid": k[2], "title": k[6], "abs": k[7], "rows": []})["rows"].append((i, r, k[3], k[4], k[5], k[8]))
    return tasks

def ask(prompt):
    r = requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json", "options": {"num_ctx": 6144, "num_predict": 900, "temperature": 0.0}}, timeout=900)
    return r.json().get("response", "")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pmid"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
    mp = json.loads((HERE / "pmid_pmc_map.json").read_text())
    done = set()
    if OUT.exists():
        for ln in OUT.read_text(encoding="utf-8").splitlines():
            try: done.add(json.loads(ln)["row"])
            except Exception: pass
    tasks = build(df, mp)
    items = [(p, t) for p, t in tasks.items() if (not a.pmid or p == a.pmid)]
    if a.limit: items = items[:a.limit]
    print(len(items), "papers;", sum(len(t["rows"]) for _, t in items), "rows", flush=True)
    for n, (pmid, t) in enumerate(items):
        rows = [x for x in t["rows"] if x[0] not in done]
        for b in range(0, len(rows), 5):
            batch = rows[b:b + 5]; blocks = []; meta = {}
            for j, (i, r, how, p, idx, ch) in enumerate(batch):
                rx = vlib.variant_regexes(r.wildtype_aa, p, r.variant_aa) if how == "variant" else [vlib.pos_mention(r.wildtype_aa, p)] if how == "position_only" else []
                ex = [excerpt(ch[k], rx) for k in idx[:2]]
                rid = f"R{j+1}"
                shown = f"{GENE_NAMES.get(r.subunit, r.subunit)} ({r.species}) {r.wildtype_aa}{p if p else r.original_position}{r.variant_aa}"
                blocks.append(f"{rid}: {shown}\n" + ("\n".join(f"  excerpt {k+1}: {e}" for k, e in enumerate(ex)) if ex else "  (no excerpt located)"))
                meta[rid] = (i, how, p, ex)
            prompt = (f"You audit a curated nicotinic acetylcholine receptor (nAChR) mutation database against the source paper.\nPAPER TITLE: {t['title']}\nABSTRACT: {t['abs'][:1800]}\n\n{DEFS}\n\n"
                      "For each row below (the database label is hidden on purpose), read its excerpts (tables appear as 'cell | cell') and decide what THE PAPER reports for exactly that substitution in that subunit.\n"
                      "Fields per row: \"is_compound\" (true if the paper only studied it combined with another mutation, false if as a single point mutant, null if unclear), "
                      "\"paper_effect\" (one of GOF, LOF, NNE, unclear), "
                      "\"quote\" (<=30 words copied VERBATIM from the excerpts that supports your decision, or \"\"), \"note\" (<=20 words).\n"
                      "Be conservative: answer unclear when the excerpt gives no direction of effect.\n\nROWS:\n" + "\n".join(blocks) +
                      '\n\nReturn ONE JSON object: {"R1": {"is_compound":..., "paper_effect":"...", "quote":"...", "note":"..."}, ...}')
            try:
                raw = ask(prompt); js = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            except Exception as e:
                js = {}; print("  LLM error", pmid, e, flush=True)
            with OUT.open("a", encoding="utf-8") as f:
                for rid, (i, how, p, ex) in meta.items():
                    v = js.get(rid, {}) if isinstance(js, dict) else {}
                    q = str(v.get("quote", "") or "")
                    qok = bool(q) and any(norm(q)[:60] in norm(e) or norm(q)[:60] in norm(c) for e in ex for c in [e])
                    f.write(json.dumps({"row": i, "pmid": pmid, "how": how, "pos_used": p, "verdict": v, "quote_verified": qok, "n_excerpts": len(ex)}, ensure_ascii=False) + "\n")
        print(f"[{n+1}/{len(items)}] PMID {pmid}: {len(rows)} rows", flush=True)

if __name__ == "__main__": main()

