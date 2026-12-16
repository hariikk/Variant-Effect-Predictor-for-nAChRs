"""Step 5: merge the blind Sonnet re-check (verdicts2/) with the Haiku screen and the database; verify Sonnet quotes against the paper text;
classify each of the 68 rows; write sonnet_recheck.csv + sonnet_review.xlsx (clickable PMID/DOI) and print a summary.
Run: python -X utf8 datacheck/verify_haiku/05_compare.py"""
import json, re, glob
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
def norm(s): return re.sub(r"[^a-z0-9]+", " ", re.sub(r"[‘’“”′″]", "'", str(s)).lower()).strip()
def quote_ok(q, text_n):
    qn = norm(q)
    if not qn: return None
    if qn in text_n: return True
    w = qn.split()
    if len(w) < 4: return False
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return sum(x in text_n for x in g) / len(g) >= 0.8
m = pd.read_csv(HERE / "haiku_row_status.csv")
recs = []
for f in sorted(glob.glob(str(HERE / "verdicts2" / "*.json"))):
    p = Path(f).stem
    text_n = norm((HERE / "packs" / f"{p}.txt").read_text(encoding="utf-8"))
    for v in json.loads(Path(f).read_text(encoding="utf-8")):
        v = dict(v); v["s_pmid"] = p; v["s_quote_ok"] = quote_ok(v.get("quote", ""), text_n); recs.append(v)
S = pd.DataFrame(recs).rename(columns={c: "s_" + c for c in ["found", "paper_name", "paper_effect", "numbers", "verdict", "suggested_label", "confidence", "quote", "reason"]})
S["row_id"] = S.row_id.astype(int)
H = m[["row_id", "species", "subunit", "wildtype_aa", "original_position", "position", "variant_aa", "effect", "technique", "pathology", "doi", "status", "found", "paper_effect", "paper_pmid"]].rename(columns={"status": "h_status", "found": "h_found", "paper_effect": "h_paper_effect"})
X = S.merge(H, on="row_id", how="left")
dbmap = {"No net effect": "NNE", "LOF": "LOF", "GOF": "GOF"}
X["db"] = X.effect.map(dbmap)
def cls(r):
    v, q = r.s_verdict, r.s_quote_ok
    if v == "db_label_wrong":
        if q is False: return "sonnet_wrong_but_quote_unverified"
        return "ERROR_both" if r.h_paper_effect == r.s_paper_effect else "ERROR_sonnet_only"
    if v == "db_label_supported": return "false_alarm (Sonnet supports db)"
    return "cannot_determine"
X["class"] = X.apply(cls, axis=1)
X["new_label_suggested"] = X.apply(lambda r: r.s_suggested_label if r.s_verdict == "db_label_wrong" else "", axis=1)
X.to_csv(HERE / "sonnet_recheck.csv", index=False)
print("rows:", len(X), "| sonnet quotes verified:", f"{X.s_quote_ok.dropna().mean():.1%}")
print(X["class"].value_counts().to_string())
print("\nby haiku status x sonnet class:"); print(pd.crosstab(X.h_status, X["class"]).to_string())
print("\nsonnet confidence among ERROR rows:"); print(X[X["class"].str.startswith("ERROR")].s_confidence.value_counts().to_string())
cols = ["row_id", "class", "species", "subunit", "wildtype_aa", "original_position", "position", "variant_aa", "effect", "new_label_suggested", "s_confidence", "s_paper_effect", "h_paper_effect", "h_status", "s_found", "s_paper_name", "s_numbers", "s_quote", "s_quote_ok", "s_reason", "s_pmid", "PMID_link", "doi", "technique", "pathology"]
X["PMID_link"] = X.s_pmid.map(lambda p: f"https://pubmed.ncbi.nlm.nih.gov/{p}/")
order = {"ERROR_both": 0, "ERROR_sonnet_only": 1, "sonnet_wrong_but_quote_unverified": 2, "cannot_determine": 3}
X = X.sort_values("class", key=lambda s: s.map(order).fillna(9))
with pd.ExcelWriter(HERE / "sonnet_review.xlsx", engine="openpyxl") as w:
    X[cols].to_excel(w, index=False, sheet_name="recheck")
    ws = w.sheets["recheck"]; hi = {c: i + 1 for i, c in enumerate(cols)}
    for r in range(2, len(X) + 2):
        for c in ("PMID_link", "doi"):
            cell = ws.cell(row=r, column=hi[c])
            if isinstance(cell.value, str) and cell.value.startswith("http"): cell.hyperlink = cell.value; cell.style = "Hyperlink"
        pc = ws.cell(row=r, column=hi["s_pmid"]); pc.hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{pc.value}/"; pc.style = "Hyperlink"
    for c, wd in {"s_quote": 70, "s_reason": 50, "s_numbers": 40, "class": 26, "PMID_link": 34, "doi": 34}.items(): ws.column_dimensions[ws.cell(row=1, column=hi[c]).column_letter].width = wd
print("->", HERE / "sonnet_review.xlsx")
