"""Step 3: merge Haiku verdicts (verdicts/<pmid>.json) with the plus5 rows, verify every quote against the paper text (anti-hallucination guard),
derive a row-level status, write haiku_row_status.csv + haiku_review.xlsx (clickable PMID/DOI) + print a summary.
Run: python -X utf8 datacheck/verify_haiku/03_summarize.py"""
import json, re, sys, glob
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
df = pd.read_csv(REPO/"VEP Nachr2/results/plus5_rows.csv"); df["row_id"] = range(len(df))
def norm(s): return re.sub(r"[^a-z0-9]+", " ", re.sub(r"[‘’“”′″]", "'", str(s)).lower()).strip()
def quote_ok(q, text_n):
    qn = norm(q)
    if not qn: return None
    if qn in text_n: return True
    w = qn.split()
    if len(w) < 4: return qn in text_n
    grams = [" ".join(w[i:i+4]) for i in range(len(w)-3)]
    return sum(g in text_n for g in grams) / len(grams) >= 0.8
recs, bad_files = [], []
for f in sorted(glob.glob(str(HERE/"verdicts"/"*.json"))):
    pmid = Path(f).stem
    try: vs = json.loads(Path(f).read_text(encoding="utf-8"))
    except Exception as e: bad_files.append((pmid, str(e)[:80])); continue
    text_n = norm((HERE/"packs"/f"{pmid}.txt").read_text(encoding="utf-8"))
    expect = {r["row_id"] for r in json.loads((HERE/"rows"/f"{pmid}.json").read_text(encoding="utf-8"))}
    got = set()
    for v in vs:
        try: rid = int(v["row_id"])
        except Exception: continue
        got.add(rid); v = dict(v); v["row_id"] = rid; v["paper_pmid"] = pmid; v["quote_ok"] = quote_ok(v.get("quote", ""), text_n); recs.append(v)
    if expect - got: bad_files.append((pmid, f"missing rows {sorted(expect-got)[:8]}"))
V = pd.DataFrame(recs)
if V.empty: print("no verdicts"); sys.exit()
for c in ["found", "paper_effect", "agree"]: V[c] = V[c].astype(str).str.strip()
# an 'agree' claim without a verifiable quote is downgraded
V["agree_v"] = V.apply(lambda r: r.agree if (r.agree == "unclear" or r.quote_ok) else "unverified_" + r.agree, axis=1)
def status(g):
    a = set(g.agree_v)
    if "yes" in a and "no" not in a: return "confirmed"
    if "no" in a and "yes" not in a: return "contradicted"
    if "yes" in a and "no" in a: return "mixed_papers"
    if any(x.startswith("unverified_no") for x in a): return "unverified_contradiction"
    if any(x.startswith("unverified_yes") for x in a): return "unverified_confirm"
    if set(g.found) <= {"absent"}: return "variant_absent"
    return "unclear"
S = pd.Series({rid: status(g) for rid, g in V.groupby("row_id")}, name="status").rename_axis("row_id").reset_index()
M = df.merge(S, on="row_id", how="left"); M["status"] = M.status.fillna("not_checked (no OA text)")
best = V.sort_values("agree_v", key=lambda s: s.map({"no": 0, "yes": 1}).fillna(2)).drop_duplicates("row_id")  # contradicting verdict first
M = M.merge(best[["row_id", "paper_pmid", "found", "paper_name", "paper_effect", "agree_v", "compound", "pharm", "quote", "quote_ok", "note"]], on="row_id", how="left")
M.to_csv(HERE/"haiku_row_status.csv", index=False)
print("verdict files:", len(glob.glob(str(HERE/'verdicts'/'*.json'))), "| bad/incomplete:", bad_files[:10], "| verdict records:", len(V), "| quote verified:", f"{V.quote_ok.dropna().mean():.1%}")
print(M.status.value_counts().to_string())
chk = M[~M.status.str.startswith("not_checked")]
print("\nchecked rows:", len(chk), "| confirmed share:", f"{(chk.status=='confirmed').mean():.1%}", "| contradicted:", f"{(chk.status=='contradicted').mean():.1%}")
print("\nby db label (checked):"); print(pd.crosstab(chk.effect, chk.status).to_string())
print("\nfound-type counts:"); print(V.found.value_counts().to_string())
print("compound:", V.compound.value_counts(dropna=False).to_dict(), "| pharm:", V.pharm.value_counts(dropna=False).to_dict())
# review workbook
rev = M[M.status.isin(["contradicted", "mixed_papers", "unverified_contradiction", "variant_absent"]) | M.found.isin(["renumbered"])].copy()
rev["PMID_link"] = rev.paper_pmid.map(lambda p: f"https://pubmed.ncbi.nlm.nih.gov/{p}/" if isinstance(p, str) else "")
cols = ["row_id", "species", "subunit", "wildtype_aa", "original_position", "position", "variant_aa", "effect", "status", "paper_effect", "found", "paper_name", "compound", "pharm", "quote", "quote_ok", "note", "paper_pmid", "PMID_link", "doi", "technique", "pathology"]
with pd.ExcelWriter(HERE/"haiku_review.xlsx", engine="openpyxl") as w:
    rev[cols].to_excel(w, index=False, sheet_name="to_review")
    ws = w.sheets["to_review"]; hi = {c: i+1 for i, c in enumerate(cols)}
    for r in range(2, len(rev)+2):
        for c in ("PMID_link", "doi"):
            cell = ws.cell(row=r, column=hi[c]); v = cell.value
            if isinstance(v, str) and v.startswith("http"): cell.hyperlink = v; cell.style = "Hyperlink"
        pc = ws.cell(row=r, column=hi["paper_pmid"]); pv = pc.value
        if pv: pc.hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{pv}/"; pc.style = "Hyperlink"
    for c, wd in {"quote": 70, "note": 40, "status": 18, "PMID_link": 34, "doi": 34}.items(): ws.column_dimensions[ws.cell(row=1, column=hi[c]).column_letter].width = wd
print("review rows:", len(rev), "->", HERE/"haiku_review.xlsx")
