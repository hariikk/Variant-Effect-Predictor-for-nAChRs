"""Step 6: HARSH blind re-check with the strongest local model (qwen3.8:27b) on the rows the first 7B pass flagged.
Queue (resumable): all 'DISAGREE' rows of verdict_table.csv, then 40 random 'agree' control rows (calibrates the 27B: it should say the same as 7B + db),
then the 'unclear' rows.  BLIND (db label never shown), strict numeric rules, <=4 excerpts of 700 chars, minimal output.
A verdict counts only when the quote is found verbatim in the paper text AND contains a number or an explicit effect word.
Output: datacheck/verify_v3/harsh27b_verdicts.jsonl     python -X utf8 datacheck/verify_v3/06_harsh27b.py [--limit N]"""
import sys, json, re, argparse, importlib.util, random, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd, requests
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("harsh05", HERE / "05_harsh.py"); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
sys.stdout.reconfigure(encoding="utf-8")
MODEL = "qwen3.8:27b"; OUT = HERE / "harsh27b_verdicts.jsonl"

def ask27(prompt):
    r = requests.post(f"{H.OLLAMA}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json", "think": False,
                      "options": {"num_ctx": 4096, "num_predict": 160, "temperature": 0.0}}, timeout=3600)
    return r.json().get("response", "")

def prompt27(t):
    return ("You audit a nicotinic receptor mutation database against the paper. BLIND task: decide what the PAPER reports for exactly one substitution.\n"
            f"PAPER: {t['title']}\nSUBSTITUTION: {t['shown']} (read the residue letters and number exactly; other subunits, other residues, double mutants and wild-type rows do not count)\n\n"
            "EXCERPTS (tables are 'cell | cell'; column headers may be missing, then use the caption text or say unknown):\n" + "\n".join(f"[{k+1}] {e}" for k, e in enumerate(t["ex"])) +
            "\n\nCLASS RULES (strict): GOF = >=3-fold lower EC50 / higher agonist sensitivity / slower desensitisation / higher open probability or gating equilibrium / larger current / slow-channel syndrome. "
            "LOF = >=3-fold higher EC50 / no or strongly reduced current / impaired gating / fast-channel. NNE = paper states not different from wild type, or 0.67-1.5 fold. "
            "Changes between 1.5 and 3 fold, or any result you cannot attribute to this exact single mutant, are 'unknown'. If the mutant is only studied combined with another mutation answer 'compound'.\n"
            'Return JSON: {"class":"GOF|LOF|NNE|unknown|compound","quote":"<=25 words copied verbatim from an excerpt","fold":"number or empty"}')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    v = pd.read_csv(HERE / "verdict_table.csv")
    df, _ = H.L.dedupe_variants(H.L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
    mp = json.loads((HERE / "pmid_pmc_map.json").read_text())
    tasks = {t["row"]: t for t in H.build(df, mp)}
    dis = v[v.status == "DISAGREE"].row.tolist(); ag = v[v.status == "agree"].row.tolist(); un = v[v.status == "unclear"].row.tolist()
    random.Random(0).shuffle(ag); queue = [(r, "disagree") for r in dis] + [(r, "agree_ctrl") for r in ag[:40]] + [(r, "unclear") for r in un]
    queue = [(r, g) for r, g in queue if r in tasks]
    done = set()
    if OUT.exists():
        for ln in OUT.read_text(encoding="utf-8").splitlines():
            try: done.add(json.loads(ln)["row"])
            except Exception: pass
    todo = [(r, g) for r, g in queue if r not in done]
    if a.limit: todo = todo[:a.limit]
    print(len(queue), "queued;", len(todo), "to do", flush=True)
    for n, (r, grp) in enumerate(todo):
        t = tasks[r]
        try:
            raw = ask27(prompt27(t)); js = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception as e:
            js = {"class": "ERROR", "err": str(e)[:80]}
        q = str(js.get("quote", "") or ""); nq = H.norm(q)[:60]
        qok = bool(nq) and any(nq in H.norm(e) for e in t["ex"])
        strong = qok and (bool(H.HAS_NUM.search(q)) or bool(H.EFFECT_WORDS.search(q)))
        c = str(js.get("class", "")).upper(); c = {"NNE": "No net effect"}.get(c, c)
        js["strong"] = strong; js["quote_verified"] = qok
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"row": r, "group": grp, "pmid": t["pmid"], "shown": t["shown"], "db_label": t["label"], "res": js}, ensure_ascii=False) + "\n")
        if n % 5 == 0: print(f"[{n+1}/{len(todo)}] {grp} {t['shown']} db={t['label']} -> {js.get('class')} strong={strong}", flush=True)

if __name__ == "__main__": main()
