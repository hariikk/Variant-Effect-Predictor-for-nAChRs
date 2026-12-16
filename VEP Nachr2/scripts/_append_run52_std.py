# -*- coding: utf-8 -*-
import json, nbformat
r = json.load(open("results/headline_plus.json"))
nb = nbformat.read("results.ipynb", as_version=4); nb.cells = [c for c in nb.cells if not ''.join(c.source).startswith("## Run 52")]
rows = []
for k, v in r.items():
    m, lo, hi = v["mean"], v["lo"], v["hi"]
    rows.append(f"| {k} (n={v['n']}) | {m[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {m[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} | {m[5]:.3f} | {m[6]:.3f} |")
b = list(r.values())[0]["baseline"]; p = r["plus: 763 + new rows (all rows)"]
md = f"""## Run 52 — Headline numbers on the original and the enlarged table (fixed ExtraTrees, standard 5-fold CV, 20 seeds)

Fixed ExtraTrees (500 trees, min_samples_leaf 3, class-balanced), all 82 features, no tuning. Metrics are the mean over 20 seeds; the 95% intervals are a row bootstrap (2,000 resamples) of the seed-averaged out-of-fold class probabilities, so they describe the uncertainty from having only a few hundred variants, not seed noise.

| data | macro-F1 [95% CI] | micro-F1 = accuracy [95% CI] | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}
| always predict LOF (original rows) | {b[0]:.3f} | {b[1]:.3f} | {b[2]:.3f} | {b[3]:.3f} | {b[4]:.3f} | 0.000 | 0.000 |

In the pooled run the 763 original rows alone score macro {p['orig_part'][0]:.3f} / micro {p['orig_part'][1]:.3f} and the 147 new rows alone macro {p['new_part'][0]:.3f} / micro {p['new_part'][1]:.3f} (the new rows are 52% LOF, 27% GOF, 20% NNE, which is why their micro-F1 is higher than their macro-F1). The enlarged table scores about +0.014 macro-F1 higher than the original table; part of that is simply that the new rows are slightly easier to predict (they cluster in well-covered positions of muscle α1), so Run 49 Table 3 (new rows added to the *training* folds only, evaluated on the old rows) is the cleaner estimate of the benefit: +0.006 for ExtraTrees and +0.011 for RandomForest. The CIs overlap, as expected for ~800–900 rows.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
