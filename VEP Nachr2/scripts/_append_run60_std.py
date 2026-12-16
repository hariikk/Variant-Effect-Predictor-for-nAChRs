# -*- coding: utf-8 -*-
import json, numpy as np, nbformat
r = json.load(open("results/gnomad_check.json"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 60 ")]
rows = []
for tag, nm in (("base", "without positional encoding"), ("enc", "with positional encoding")):
    for k in ("common (AF>=1e-4)", "uncommon (1e-5..1e-4)", "singletons (AC=1, sample)"):
        v = r[f"{tag}|{k}"]; m = v["mean"]; sh = np.array(v["share_pred"]) / v["n"]
        rows.append(f"| {nm} | {k} | {v['n']} | {m[0]:.3f} / {m[1]:.3f} / {m[2]:.3f} | {sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f} |")
md = f"""## Run 60 — External sanity check against population frequency (gnomAD r4) — a limitation, not a result

A fixed ExtraTrees (500 trees, 5 seeds averaged) was trained on the whole v3 table and applied to gnomAD missense variants in the 16 genes that are *not* in the table: common (allele frequency ≥ 1e-4), uncommon (1e-5 to 1e-4) and a random sample of singletons (allele count 1). If the model had learned "this substitution is functionally tolerated", the mean probability of *No net effect* should be clearly higher for common variants than for singletons.

| model | gnomAD group | variants | mean P(LOF) / P(NNE) / P(GOF) | predicted share LOF / NNE / GOF |
|---|---|---:|---|---|
{chr(10).join(rows)}

The groups are almost indistinguishable (mean P(NNE) 0.30 vs 0.29 without the encoding, 0.32 vs 0.31 with it), and about 35–42% of random population variants are called GOF. So the classifier separates LOF / NNE / GOF among *functionally characterised* variants; it is **not** a tolerance or pathogenicity filter and must not be applied to unselected variants without a separate pathogenicity step. This agrees with the earlier finding that pathogenicity-style features (AlphaMissense, conservation) do not help the direction task, and it is the main caveat for any proteome-wide use.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
