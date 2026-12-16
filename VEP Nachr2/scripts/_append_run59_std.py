# -*- coding: utf-8 -*-
import json, numpy as np, nbformat
B = json.load(open("results/breakdown_plus3.json"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 59 ")]
def conf(t):
    c = np.array(B[t]["confusion"]); rec = c / c.sum(1, keepdims=True); prec = c / c.sum(0, keepdims=True)
    names = ["LOF", "NNE", "GOF"]; rows = [f"| true {n} | {c[i,0]} | {c[i,1]} | {c[i,2]} | {rec[i,i]:.2f} |" for i, n in enumerate(names)]
    rows.append(f"| precision | {prec[0,0]:.2f} | {prec[1,1]:.2f} | {prec[2,2]:.2f} | |"); return "\n".join(rows)
sp = "\n".join(f"| {s} | {B['base']['species'][s]['n']} | {B['base']['species'][s]['macro']:.3f} / {B['base']['species'][s]['micro']:.3f} | {B['enc']['species'][s]['macro']:.3f} / {B['enc']['species'][s]['micro']:.3f} |" for s in ("human", "mouse", "rat"))
gr = []
for g, v in B["enc"]["gene"].items():
    vb = B["base"]["gene"][g]; gr.append((v["n"], f"| {g} | {v['n']} | {v['lof']} / {v['nne']} / {v['gof']} | {vb['micro']:.2f} | {v['micro']:.2f} |"))
gr = "\n".join(r for _, r in sorted(gr, key=lambda x: -x[0]))
md = f"""## Run 59 — Where does the model work? (fixed ExtraTrees, v3 table, standard 5-fold CV, 20 seeds)

**How to read this run.** *With encoding* means the model also receives seven extra numbers per variant that summarise what the labelled variants close to it in the same subunit look like (the share of LOF / no-net-effect / GOF variants within ±5 residues, how many there are, and the distance to the nearest labelled variant of each class; Run 54). They are rebuilt inside every training fold from the training labels only, so a test variant never sees its own label or any other test label. *Without encoding* is the same model on the original 82 features only. Both use identical folds, so the two columns differ only by those seven numbers. The confusion matrices show how the model's predictions fall per true class, per-species and per-subunit tables show where the gain comes from.

All numbers come from the seed-averaged out-of-fold class probabilities (the average over 20 differently seeded fold assignments, a larger ensemble than a single seed, which is why the pooled scores — base {B['base']['overall'][0]:.3f} / {B['base']['overall'][1]:.3f}, with the positional encoding {B['enc']['overall'][0]:.3f} / {B['enc']['overall'][1]:.3f} macro / micro — are a little higher than the per-seed means in Run 58).

**Confusion matrix, with positional encoding** (rows = true class, columns = predicted)

| | pred LOF | pred NNE | pred GOF | recall |
|---|---:|---:|---:|---:|
{conf('enc')}

**Confusion matrix, without the encoding**

| | pred LOF | pred NNE | pred GOF | recall |
|---|---:|---:|---:|---:|
{conf('base')}

**By species** (macro / micro-F1)

| species | rows | without encoding | with encoding |
|---|---:|---|---|
{sp}

**By subunit** (micro-F1 = accuracy; class counts LOF / NNE / GOF; sorted by size)

| subunit | rows | LOF / NNE / GOF | without encoding | with encoding |
|---|---:|---|---:|---:|
{gr}

Reading guide: GOF and NNE remain the harder classes (GOF recall 0.62 and NNE recall 0.66 with the encoding, LOF 0.81). The encoding lifts the middle-sized subunits most (CHRNB2 0.67 → 0.78, CHRNB1 0.62 → 0.72, CHRNA4 0.65 → 0.72, CHRND 0.77 → 0.82) and barely changes the two largest (CHRNA1 0.78 → 0.79, CHRNA7 0.68 → 0.69); a few small or hard subunits get worse (CHRNB4 0.55 → 0.49, CHRNA9 0.64 → 0.56, CHRNA2 and CHRNG with only 7 rows each), so per-subunit differences below ~20 rows should not be over-read. Rat variants gain the most among species (macro-F1 0.60 → 0.66)."""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
