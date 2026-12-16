import json
p = "results.ipynb"; nb = json.load(open(p, encoding="utf8"))
md = r"""## Run 68 — Realistic score with all features: random vs paper-grouped CV, per species, cross-subunit pooling, two label audits

**Protocol.** v3 table (943 rows; P272V corrected, see below), fixed ExtraTrees (500 trees, `min_samples_leaf=2`, balanced_subsample), 82 base features + in-fold sequence-neighbour block (Run 54) + in-fold 3-D neighbour block (Run 66), 10 seeds. Random = stratified 5-fold; paper = `StratifiedGroupKFold` on `make_paper_group_key` (PMID + variant-key components, 120 groups, largest 221 rows). Scripts: `scripts/run_realistic_scores.py`, `scripts/run_realistic2.py`.

**Table 1 — what is removed or added (all rows scored)**

| arm | CV | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p-value |
|---|---|---|---|---|---|---|---|---|
| base 82 | random | 0.6740 | 0.6992 | 0.6992 | 0.626 | 0.776 | 0.621 | |
| base 82 + sequence neighbours | random | 0.6929 | 0.7186 | 0.7186 | 0.650 | 0.795 | 0.634 | |
| full (+3-D neighbours) | random | 0.6968 | 0.7214 | 0.7214 | 0.657 | 0.793 | 0.641 | |
| full minus species one-hot | random | 0.6767 | 0.7030 | 0.7030 | 0.624 | 0.782 | 0.624 | |
| full minus 16 gene one-hot | random | 0.6919 | 0.7168 | 0.7168 | 0.651 | 0.790 | 0.635 | |
| base 82 | paper | 0.5031 | 0.5498 | 0.5498 | 0.386 | 0.686 | 0.437 | |
| base 82 + sequence neighbours | paper | 0.4877 | 0.5367 | 0.5367 | 0.361 | 0.670 | 0.432 | |
| full | paper | 0.5002 | 0.5467 | 0.5467 | 0.370 | 0.673 | 0.458 | |
| full minus species one-hot | paper | 0.4850 | 0.5337 | 0.5337 | 0.335 | 0.657 | 0.464 | |
| full minus 16 gene one-hot | paper | 0.5046 | 0.5495 | 0.5495 | 0.383 | 0.675 | 0.456 | |

(Table 1 ran before the P272V fix; Table 2 after. One relabelled row plus a changed row order moves "full" by +0.004 macro, which is the seed/fold noise level.)

**Table 2 — per species and cross-subunit pooled neighbours (after the P272V fix)**

| arm | CV | subset | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p-value |
|---|---|---|---|---|---|---|---|---|---|
| full | random | all | 0.7004 | 0.7240 | 0.7240 | 0.659 | 0.794 | 0.648 | |
| full | random | human | 0.6856 | 0.7229 | 0.7229 | 0.608 | 0.800 | 0.648 | |
| full | random | mouse | 0.7035 | 0.7522 | 0.7522 | 0.576 | 0.849 | 0.686 | |
| full | random | rat | 0.6634 | 0.6933 | 0.6933 | 0.774 | 0.630 | 0.586 | |
| full | paper | all | 0.5074 | 0.5533 | 0.5533 | 0.376 | 0.678 | 0.468 | |
| full | paper | human | 0.5068 | 0.6010 | 0.6010 | 0.248 | 0.738 | 0.535 | |
| full | paper | mouse | 0.4663 | 0.5348 | 0.5348 | 0.262 | 0.639 | 0.498 | |
| full | paper | rat | 0.3546 | 0.4091 | 0.4091 | 0.574 | 0.331 | 0.160 | |
| + cross-subunit pooled neighbours (radius 5, alpha7 universal position) | random | all | 0.6967 | 0.7218 | 0.7218 | 0.656 | 0.794 | 0.640 | |
| + cross-subunit pooled neighbours (radius 5) | paper | all | 0.5095 | 0.5576 | 0.5576 | 0.375 | 0.685 | 0.469 | |
| + pooled neighbours radius 2 | random | all | 0.6940 | 0.7189 | 0.7189 | 0.652 | 0.792 | 0.638 | |
| + pooled neighbours radius 2 | paper | all | 0.5020 | 0.5494 | 0.5494 | 0.369 | 0.678 | 0.458 | |
| + pooled neighbours radius 5 and 2 | random | all | 0.6875 | 0.7135 | 0.7135 | 0.645 | 0.788 | 0.629 | |
| + pooled neighbours radius 5 and 2 | paper | all | 0.5026 | 0.5489 | 0.5489 | 0.371 | 0.675 | 0.462 | |

**Takeaways.**
1. The realistic score for a new study is about **0.50 macro / 0.55 micro** (paper-grouped); the random-fold 0.70 / 0.72 is inflated by same-paper rows. For human rows only: random 0.686 / 0.723, paper 0.507 / 0.601. The always-LOF baseline is 0.22 / 0.50.
2. The neighbour encodings lift random CV by +0.02 and paper CV by 0 (base 0.503, full 0.500): they exploit rows of the same paper.
3. The species flag is legitimate input but carries signal (random -0.020, paper -0.015 when removed); it is constant for human deployment, hence the per-species rows. In paper CV the human NNE-F1 is only 0.25: no-net-effect rows are the hard class for a new paper.
4. Pooling neighbours across subunits through the alpha7 alignment is null (paper +0.002, random -0.004 to -0.013).
5. Homolog (GABRB3/GlyR) rows remain null (Run 48); not pursued further.

**Label audits.**
- Human CHRNA1 P272V GOF -> No net effect: PMC2483337 Table I (ACh single-channel): Theta2 32 +- 1.45 vs wild type 26.5 +- 0.79 (ratio 1.2), the same < 3x rule as the seven earlier corrections. Added to `label_corrections.csv`; v3 rebuilt (only this row changed; backup in `data/raw/plus3_backup_pre_p272v`).
- Human CHRNA1 E45R **kept LOF**: both GOF datasets (PMID 18040058 mouse, 30635369 human) use *choline*, and PMC3552258 reports that the E45R effect depends on the agonist; the ACh label (PMID 16281039, LOF; human E45A/E45K are LOF too) is the project convention. The ACh data of 16281039 is paywalled and was not read; this rests on the abstracts. The mouse E45R choline GOF row stays in v3, documented here.
- 111 of the 256 candidate new rows come from tables measured with choline (the three Auerbach papers 18040057/8/9 and 30635369); their labels are relative to choline-activated wild type.
"""
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)})
json.dump(nb, open(p, "w", encoding="utf8"), ensure_ascii=False, indent=1)
