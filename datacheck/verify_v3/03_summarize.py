"""Step 3: join the blind verdicts with the training table and list disagreements.  python -I datacheck/verify_v3/03_summarize.py"""
import sys, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "VEP Nachr2"))
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
v = [json.loads(l) for l in (HERE / "rows_verdicts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
lab = {"GOF": "GOF", "LOF": "LOF", "NNE": "No net effect"}
out = []
for x in v:
    r = df.loc[x["row"]]; pe = lab.get(str(x["verdict"].get("paper_effect", "")).upper().strip())
    status = "unclear" if pe is None else ("agree" if pe == r.effect else "DISAGREE")
    out.append({"row": x["row"], "species": r.species, "gene": r.subunit, "orig_pos": r.original_position, "pos": r.position, "wt": r.wildtype_aa, "mt": r.variant_aa, "label": r.effect, "paper_effect": pe or str(x["verdict"].get("paper_effect")), "status": status,
                "compound": x["verdict"].get("is_compound"), "how": x["how"], "quote_verified": x["quote_verified"], "quote": x["verdict"].get("quote", ""), "pmid": r.pmid, "entry_by": r.entry_by, "technique": r.technique})
o = pd.DataFrame(out); o.to_csv(HERE / "verdict_table.csv", index=False)
print(len(o), "rows verified"); print(o.status.value_counts().to_dict()); print(o.groupby("quote_verified").status.value_counts().unstack(fill_value=0))
print("compound flagged:", (o.compound == True).sum())
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
d = o[(o.status == "DISAGREE") & o.quote_verified]
print("\nDISAGREE with verified quote:", len(d)); print(d[["gene", "orig_pos", "wt", "mt", "species", "label", "paper_effect", "pmid", "quote"]].to_string())
