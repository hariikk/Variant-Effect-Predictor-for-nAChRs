# -*- coding: utf-8 -*-
import json, numpy as np, nbformat
r = json.load(open("results/learning_curve.json")); n_tr = 0.8 * 943
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 61 ")]
rows = []
for f in ("0.25", "0.5", "0.75", "1.0"):
    b, e = np.array(r[f"{f}|base"]), np.array(r[f"{f}|enc"]); rows.append(f"| {float(f)*100:.0f}% (≈{float(f)*n_tr:.0f} rows) | {b[:,0].mean():.4f} / {b[:,1].mean():.4f} | {e[:,0].mean():.4f} / {e[:,1].mean():.4f} | {e[:,0].mean()-b[:,0].mean():+.4f} |")
b = [np.array(r[f"{f}|base"])[:, 0].mean() for f in ("0.25", "0.5", "0.75", "1.0")]
md = f"""## Run 61 — Learning curve on the v3 table (does more data still help?)

Within each standard 5-fold split the *training* part is randomly thinned to 25 / 50 / 75 / 100% (the test fold is untouched); fixed ExtraTrees, 10 seeds; the positional encoding (Run 54) is computed from the thinned training rows only. Cells are macro-F1 / micro-F1.

| training data per fold | without encoding | with encoding | encoding gain (macro) |
|---|---|---|---:|
{chr(10).join(rows)}

Without the encoding each extra quarter of the data adds {b[1]-b[0]:+.3f}, {b[2]-b[1]:+.3f} and {b[3]-b[2]:+.3f} macro-F1: the curve is flattening but has not reached a plateau, so a further ~25% of labelled variants is still worth roughly +0.01 macro-F1. The encoding adds about +0.01 at every size. (These are random subsamples of rows, so they say nothing about which kind of new data would help most.)
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
