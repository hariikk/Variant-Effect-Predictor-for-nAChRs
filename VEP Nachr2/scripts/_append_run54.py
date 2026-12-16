# -*- coding: utf-8 -*-
import json, sys
import numpy as np, nbformat
sys.stdout.reconfigure(encoding="utf-8")
d = json.load(open("results/hierarchical.json"))
rows = []
for k, v in d.items():
    _, fs, kind = k.split("|")
    m = {a: np.mean(b) for a, b in v.items()}
    rows.append(f"| {'flat RF' if kind=='flat' else 'two-stage RF'} | {fs} | {m['base']:.3f} / {m['micro']:.3f} | {m['tuned']:.3f} / {m['tuned_micro']:.3f} | {m['tuned']-m['base']:+.3f} |")
md = f"""## Run 54 — Two-stage classifier, and a verdict ledger for the Run 48–53 ideas

### Table 1 — hierarchical classifier (stage 1: NNE vs LOF+GOF; stage 2: LOF vs GOF), fixed RF, paper CV, 10 seeds, 763 rows
| model | feature set | macro / micro-F1, plain argmax | macro / micro-F1, nested decision weights | gain from weights (macro) |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

Takeaway: splitting the problem in two does not help. All four rows end at 0.499–0.509 once decision weights are tuned, and the plain two-stage model (0.463) is no better than flat RF (0.469). The NNE-vs-rest step is the weak one (Run 48 Table 3: NNE has no cross-paper positional signature), and a second stage cannot repair it. The decision weights are what lift RF, not the structure.

### Table 2 — verdict ledger (macro-F1; every row is a paired-by-seed comparison on the same 763 rows, so p-values are optimistic)
| idea | where | best effect found | verdict |
|---|---|---|---|
| deep ortholog conservation (140–260 species) | Run 49 | none (ET, RF) | null |
| paralog features (45 cys-loop paralogs, aligned) | Run 49 | CatBoost +0.014 (p=0.018); RF +0.0005; ET 0 | model-specific, not robust |
| in-fold neighbourhood label transfer | Run 49 | ±0.01 | null / mixed |
| ThermoMPNN ΔΔG | Run 49 / 51 | ET ≤ +0.006 (p=0.007) although it separates LOF vs NNE (p=5e-6) | tiny |
| universal CHRNA7-frame position | Run 53 | none | null |
| two-stage classifier | Run 54 | 0 | null |
| per-class decision multipliers | Run 50 | RF +0.038 (10/10 seeds); none for CatBoost, ET, ensemble | only fixes a weak RF |
| replace Optuna by fixed or small-grid hyper-parameters | Run 50 | CatBoost 0.458 → 0.50–0.51; RF 0.48 → 0.50 | **main finding** |
| ExtraTrees instead of RF / CatBoost | Run 50 / 51 | 0.508 nested grid; 0.495 inside Optuna pipeline | best simple model |
| prune 3-species conservation + core structure (72 features) | Run 51 | ET +0.02 (p<0.001, two seed sets); −0.01 leave-genes-out | helps known-gene, hurts unseen-gene |
| GO / tissue / PPI on pruned set | Run 51 | −0.026 paper CV (+0.009 random, +0.016 leave-genes-out) | scenario-dependent |
| GABRB3 cys-loop augmentation with ET | Run 51 | +0.003 | null |
| PubTator tier-A paper discovery | Run 47 | 17 papers listed, none read yet | no rows added |
"""
nb = nbformat.read("results.ipynb", as_version=4); nb.cells.append(nbformat.v4.new_markdown_cell(md)); nbformat.write(nb, "results.ipynb"); print("ok", len(nb.cells)); print(md[:1100])
