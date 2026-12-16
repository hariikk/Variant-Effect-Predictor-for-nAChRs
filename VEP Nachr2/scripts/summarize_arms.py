"""Summarise an arms run: python scripts/summarize_arms.py results/<dir> [baseline-name-suffix]
Prints macro/micro/per-class and paired (by seed) one-sided t-test vs '<mode> | 82-feat baseline'."""
import sys, glob, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from vep_nachr2.stats import paired_greater
d = sys.argv[1]; base_name = sys.argv[2] if len(sys.argv) > 2 else "82-feat baseline"
rows = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob(f"{d}/*summary_*.csv") if "arms_summary" not in f and "stats" not in f]]).drop_duplicates(["condition", "model"])
ps = {}
for f in glob.glob(f"{d}/*perseed_*.json"): ps.update(json.load(open(f)))
out = []
for _, r in rows.iterrows():
    mode, arm = [s.strip() for s in r.condition.split("|", 1)]
    bk = f"{mode} | {base_name}|{r.model}"
    k = f"{r.condition}|{r.model}"
    delta = p = np.nan
    if k != bk and bk in ps:
        a, b = np.array(ps[k]["macro_f1"]), np.array(ps[bk]["macro_f1"])
        delta = a.mean() - b.mean(); _, p = paired_greater(a, b)
    out.append(dict(mode=mode, arm=arm, model=r.model, macro=r.macro_f1_mean, micro=r.micro_f1_mean, mcc=r.mcc_mean,
                    LOF=r.f1_LOF_mean, NNE=r["f1_No net effect_mean"], GOF=r.f1_GOF_mean, d_macro=delta, p=p))
o = pd.DataFrame(out).sort_values(["mode", "model", "arm"])
pd.set_option("display.width", 220)
print(o.round(4).to_string(index=False))
o.to_csv(f"{d}/arms_summary.csv", index=False)
