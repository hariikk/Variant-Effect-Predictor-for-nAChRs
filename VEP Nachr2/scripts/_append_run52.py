# -*- coding: utf-8 -*-
import json, sys
import nbformat
sys.stdout.reconfigure(encoding="utf-8")
r = json.load(open("results/headline_et.json"))
rows = []
for k in [k for k in r if k[0] in "ABC" and k[1] == " "]:
    m, ci, cm = r[k]["mean"], r[k]["ci_macro"], r[k]["ci_micro"]
    rows.append(f"| {k} | {m[0]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {m[1]:.3f} [{cm[0]:.3f}, {cm[1]:.3f}] | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} | {m[5]:.3f} | {m[6]:.3f} |")
b = r["baseline_always_LOF"]
sel = "\n".join(f"| {s['coverage']:.2f} | {s['min_conf']:.2f} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} |" for s in r["selective_paper"])
md = f"""## Run 52 — Headline table (fixed ExtraTrees, no tuning, 20 seeds) with uncertainty

| setting | macro-F1 [95% CI] | micro-F1 [95% CI] | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}
| always predict LOF (baseline) | {b[0]:.3f} | {b[1]:.3f} | {b[2]:.3f} | {b[3]:.3f} | {b[4]:.3f} | 0.000 | 0.000 |

A = known gene / new study (paper-grouped, 72 features); B = unseen gene (gene-grouped, 82 features); C = random folds (82 features, literature-style). Means over 20 seeds; CIs are a bootstrap over papers (A), genes (B) or rows (C) of the out-of-fold predictions, so they describe the uncertainty from having only 763 variants / 170 papers, not seed noise. The paper-level CI is wide (±0.06): the improvement from 0.47 (old headline) to 0.53 is supported by paired seed-level tests, not by non-overlapping intervals.

### Selective prediction (setting A, soft class probabilities averaged over 20 seeds)
| coverage | min. confidence | accuracy (micro-F1) | macro-F1 |
|---:|---:|---:|---:|
{sel}

Takeaway: confidence is informative. Keeping the most confident half of the variants gives accuracy 0.65 / macro-F1 0.62; the most confident quarter 0.72 / 0.65. Probabilities of tree ensembles are not calibrated, so these thresholds are for ranking, not for reporting probabilities.
"""
nb = nbformat.read("results.ipynb", as_version=4); nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print("ok", len(nb.cells)); print(md[:1200])
