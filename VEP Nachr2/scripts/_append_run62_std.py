# -*- coding: utf-8 -*-
import json, numpy as np, nbformat, sys
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
R = lambda f: json.load(open(f"results/{f}"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 62 ")]
def dp(a, b): a, b = np.array(a)[:, 0], np.array(b)[:, 0]; return a.mean() - b.mean(), paired_greater(a, b)[1]
rows = []
g = R("et_grid_enc.json")
for kind, nm in (("ET", "ExtraTrees"), ("RF", "RandomForest")):
    for ds in ("plus910", "orig763"):
        a, b = g[f"{kind}|confirm|{ds}|best"], g[f"{kind}|confirm|{ds}|default"]; d, p = dp(a, b)
        rows.append(f"| hyper-parameter grid on top of the encoding (best of 14 configs chosen on seeds 0–9; {nm}) | {'910-row table' if ds=='plus910' else '763 rows'}, seeds 10–19 | {np.mean(b,0)[0]:.4f} → {np.mean(a,0)[0]:.4f} | {d:+.4f} (p={p:.3f}) |")
rf = R("rfe_enc.json")
for mn, nm in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")):
    for k in rf:
        if k.startswith(f"{mn}|confirm|plus910|") and not k.endswith("None"):
            a, b = rf[k], rf[f"{mn}|confirm|plus910|None"]; d, p = dp(a, b)
            rows.append(f"| RFE-LR feature selection to k = {k.split('|')[-1]} of 89 columns ({nm}) | 910-row table, seeds 10–19 | {np.mean(b,0)[0]:.4f} → {np.mean(a,0)[0]:.4f} | {d:+.4f} (p={p:.3f}) |")
en = R("ensembles_enc.json")
for k, lab in (("ET+RF", "soft vote ExtraTrees + RandomForest"), ("ET+LR", "soft vote ExtraTrees + logistic regression"), ("ET+RF+CB+LR", "soft vote ExtraTrees + RF + CatBoost + LR")):
    for ds, dn in (("orig", "763 rows"), ("plus", "910-row table")):
        a, b = en[f"{k}|{ds}"], en[f"ET|{ds}"]; d, p = dp(a, b)
        rows.append(f"| {lab} vs ExtraTrees alone | {dn}, seeds 0–9 | {np.mean(b,0)[0]:.4f} → {np.mean(a,0)[0]:.4f} | {d:+.4f} (p={p:.3f}) |")
wp = R("weights_paralog.json")
for arm, lab in (("enc + weights 0.5 (non-human)", "mouse / rat rows down-weighted to 0.5 in training"), ("enc + paralog block", "extra encoding block from aligned positions of the other 15 genes")):
    for mn, nm in (("ET", "ExtraTrees"), ("RF", "RandomForest"), ("CB", "CatBoost")):
        a, b = wp[f"{mn}|{arm}"], wp[f"{mn}|enc"]; d, p = dp(a, b)
        rows.append(f"| {lab} ({nm}) | 910-row table, seeds 0–9 | {np.mean(b,0)[0]:.4f} → {np.mean(a,0)[0]:.4f} | {d:+.4f} (p={p:.3f}) |")
mu = R("multipliers_enc.json")
for k, v in mu.items():
    d, p = dp(v["with_mult"], v["without"]); rows.append(f"| per-class decision multipliers {v['best']} ({k}) | 943-row v3 table | {np.mean(v['without'],0)[0]:.4f} → {np.mean(v['with_mult'],0)[0]:.4f} | {d:+.4f} (p={p:.3f}) |")
md = f"""## Run 62 — Things tried on top of the positional encoding that did not help

Everything here builds on the ExtraTrees / RandomForest / CatBoost models with the Run 54 encoding (standard 5-fold CV, fixed models). Each row shows macro-F1 before → after and the paired one-sided p over seeds for "after is better".

| idea | table, seeds | macro-F1 | change |
|---|---|---|---|
{chr(10).join(rows)}

The only nominal gain is ExtraTrees with min_samples_leaf = 1 (+0.010, p = 0.002 on the 763 rows, but only +0.003, p = 0.15 on the 910-row table), which is not consistent enough to change the default leaf size of 3; everything else is within noise or negative. Together with Runs 50 and 55 this says the remaining headroom is in data, not in model or feature tweaks.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
