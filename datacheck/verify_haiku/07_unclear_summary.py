"""Step 7: summarise the Sonnet usability check of the 136 'unclear' rows (verdicts3/). Quote guard, row-level outcome, paper-level usable/waste, review workbook.
Run: python -X utf8 datacheck/verify_haiku/07_unclear_summary.py"""
import json, re, glob
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
def norm(s): return re.sub(r"[^a-z0-9]+", " ", re.sub(r"[‘’“”′″]", "'", str(s)).lower()).strip()
def quote_ok(q, t):
    qn = norm(q)
    if not qn: return None
    if qn in t: return True
    w = qn.split()
    if len(w) < 4: return False
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return sum(x in t for x in g) / len(g) >= 0.8
recs = []
for f in sorted(glob.glob(str(HERE / "verdicts3" / "*.json"))):
    p = Path(f).stem; t = norm((HERE / "packs" / f"{p}.txt").read_text(encoding="utf-8"))
    expect = {r["row_id"] for r in json.loads((HERE / "rows3" / f"{p}.json").read_text(encoding="utf-8"))}
    got = set()
    for v in json.loads(Path(f).read_text(encoding="utf-8")):
        v = dict(v); v["pmid"] = p; v["quote_ok"] = quote_ok(v.get("quote", ""), t); v["row_id"] = int(v["row_id"]); got.add(v["row_id"]); recs.append(v)
    if expect - got: print("MISSING rows in", p, sorted(expect - got))
V = pd.DataFrame(recs)
m = pd.read_csv(HERE / "haiku_row_status.csv")[["row_id", "species", "subunit", "wildtype_aa", "original_position", "position", "variant_aa", "effect", "technique", "pathology", "doi"]]
# a 'usable' claim needs a verified quote, otherwise it is treated as unusable/unverified
V["usable_v"] = V.apply(lambda r: "yes" if (r.usable == "yes" and r.quote_ok) else "no", axis=1)
V["rank"] = V.apply(lambda r: (0 if r.usable_v == "yes" else 1, {"high": 0, "medium": 1, "low": 2}.get(r.confidence, 3)), axis=1)
best = V.sort_values("rank").drop_duplicates("row_id")
R = m.merge(best, on="row_id", how="inner")
def outcome(r):
    if r.usable_v == "yes": return "usable_keep" if r.recommend == "keep" else ("usable_relabel" if r.recommend == "relabel" else "usable_other")
    return "unusable:" + str(r.why_unusable or "other")
R["outcome"] = R.apply(outcome, axis=1)
R.to_csv(HERE / "sonnet_unclear_rows.csv", index=False)
print("rows:", len(R), "| quote verified (all verdicts):", f"{V.quote_ok.dropna().mean():.1%}")
print(R.outcome.value_counts().to_string())
print("\nby db label:"); print(pd.crosstab(R.effect, R.outcome.str.split(":").str[0]).to_string())
print("\nby species:"); print(pd.crosstab(R.species, R.outcome.str.split(":").str[0]).to_string())
P = R.groupby("pmid").agg(n_rows=("row_id", "size"), usable=("usable_v", lambda s: int((s == "yes").sum()))).reset_index()
P["paper_class"] = P.apply(lambda r: "waste (no usable row)" if r.usable == 0 else ("fully usable" if r.usable == r.n_rows else "partly usable"), axis=1)
P["PMID_link"] = "https://pubmed.ncbi.nlm.nih.gov/" + P.pmid.astype(str) + "/"
P.to_csv(HERE / "sonnet_unclear_papers.csv", index=False)
print("\npapers:", len(P)); print(P.paper_class.value_counts().to_string()); print(P.groupby("paper_class").n_rows.sum().to_string())
R["PMID_link"] = "https://pubmed.ncbi.nlm.nih.gov/" + R.pmid.astype(str) + "/"
cols = ["row_id", "outcome", "species", "subunit", "wildtype_aa", "original_position", "position", "variant_aa", "effect", "paper_effect", "recommend", "suggested_label", "confidence", "why_unusable", "numbers", "quote", "quote_ok", "reason", "pmid", "PMID_link", "doi", "technique", "pathology"]
R = R.sort_values(["outcome", "pmid"])
with pd.ExcelWriter(HERE / "sonnet_unclear_review.xlsx", engine="openpyxl") as w:
    R[cols].to_excel(w, index=False, sheet_name="unclear_rows"); P.to_excel(w, index=False, sheet_name="papers")
    for name, df, linkcols in (("unclear_rows", R[cols], ["PMID_link", "doi"]), ("papers", P, ["PMID_link"])):
        ws = w.sheets[name]; hi = {c: i + 1 for i, c in enumerate(df.columns)}
        for r in range(2, len(df) + 2):
            for c in linkcols:
                cell = ws.cell(row=r, column=hi[c])
                if isinstance(cell.value, str) and cell.value.startswith("http"): cell.hyperlink = cell.value; cell.style = "Hyperlink"
            pc = ws.cell(row=r, column=hi["pmid"]); pc.hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{pc.value}/"; pc.style = "Hyperlink"
        for c, wd in {"quote": 70, "reason": 50, "numbers": 40, "outcome": 30, "PMID_link": 34, "doi": 34}.items():
            if c in hi: ws.column_dimensions[ws.cell(row=1, column=hi[c]).column_letter].width = wd
print("->", HERE / "sonnet_unclear_review.xlsx")
