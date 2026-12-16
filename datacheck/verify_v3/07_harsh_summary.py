"""Summarise harsh27b_verdicts.jsonl against the db labels and the first (7B blind) pass.  python -X utf8 datacheck/verify_v3/07_harsh_summary.py"""
import json, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = [json.loads(l) for l in (H / "harsh27b_verdicts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
v7 = pd.read_csv(H / "verdict_table.csv").set_index("row")
rows = []
for r in R:
    res = r["res"]; c = str(res.get("class", "")).strip(); c = {"NNE": "No net effect", "nne": "No net effect", "GOF": "GOF", "LOF": "LOF", "unknown": "unknown", "compound": "compound"}.get(c, c)
    strong = bool(res.get("strong"))
    st = "no_verified_evidence" if not strong else ("unknown/compound" if c in ("unknown", "compound", "ERROR", "") else ("agree_db" if c == {"NNE": "No net effect"}.get(r["db_label"], r["db_label"]) else "disagree_db"))
    rows.append(dict(row=r["row"], group=r["group"], pmid=r["pmid"], shown=r["shown"], db=r["db_label"], pass1_7B=v7.loc[r["row"], "paper_effect"], q27=c, strong=strong, verdict27=st))
d = pd.DataFrame(rows); d.to_csv(H / "harsh27b_table.csv", index=False)
print(len(d), "rows done"); print(pd.crosstab(d.group, d.verdict27, margins=True).to_string())
x = d[d.verdict27 == "disagree_db"]
print("\n27B still disagrees with db (quote-verified):", len(x)); print(x[["pmid", "shown", "db", "pass1_7B", "q27"]].to_string(index=False))
