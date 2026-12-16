# -*- coding: utf-8 -*-
"""Append Run 48 (ENaC grouping evidence, why NNE collapses, micro vs macro, literature ideas). Run from "VEP Nachr2"."""
import nbformat
md = r"""## Run 48 — Does ENaC group by paper? Why NNE collapses. Micro vs macro. What the VEP papers suggest

### Table 1 — ENaC repo (alexander-hagg/VEP @ 9e7ecaa): what its splitters actually separate (296 curated rows, 26 PMIDs, 5 seeds x 5 folds)
| splitter (`cv_splitter`) | group key (`vep/training/runner.py`) | test rows with a same-PMID train row | test rows with same species+subunit+position in train |
|---|---|---:|---:|
| `plain` | none (StratifiedKFold) | 97.8% | 30.3% |
| `position_ssp` (**default**, README + `run_comparison.py:76`) | species + subunit + position | **93.4%** | 0.0% |
| `pmid` (exists, never default, not in README) | PMID | 0.0% | 3.8% |

ENaC's default groups by position, not by paper: 93% of its test rows still have a same-paper row in training. Its `pmid` option exists in code but is not what the README or the headline uses. Our run of their code (RF, 5 seeds, macro-F1 / accuracy): plain 0.387 / 0.473, position_ssp 0.358 / 0.460, pmid 0.340 / 0.448 (human-only 0.402 / 0.358 / 0.357; mixed 0.391 / 0.343 / 0.313). The direction matches ours (paper grouping scores lowest) but the per-fold SD is ~0.1 on 71 human rows, so it is not significant.

### Table 2 — NNE vs GOF under paper-grouped CV (fixed RF, 5 seeds, 763 rows: LOF 383 / NNE 186 / GOF 194)
| split | class | precision | recall | F1 |
|---|---|---:|---:|---:|
| random | LOF | 0.689 | 0.836 | 0.755 |
| random | NNE | 0.635 | 0.515 | 0.569 |
| random | GOF | 0.653 | 0.497 | 0.564 |
| paper | LOF | 0.584 | 0.769 | 0.664 |
| paper | NNE | 0.359 | 0.222 | 0.274 |
| paper | GOF | 0.556 | 0.412 | 0.473 |

Paper-CV confusion (mean per seed; rows = true, cols = predicted LOF/NNE/GOF): LOF 295/47/42, NNE 123/41/22, GOF 87/27/80. Two thirds of true NNE rows are predicted LOF.

### Table 3 — does position carry label information across papers? (other-paper rows of the same gene within +-5 residues)
| class | share of all rows | rows with such a neighbour | neighbours with same label |
|---|---:|---:|---:|
| LOF | 50% | 74% | 60% |
| GOF | 25% | 75% | 46% |
| NNE | 24% | 54% | **25% (= chance)** |

NNE rows in a paper where >=50% of the paper's rows are NNE: 62% (GOF equivalent: 55%).

### Table 4 — micro vs macro (the trivial baseline matters)
| predictor | macro-F1 | micro-F1 (= accuracy) |
|---|---:|---:|
| always predict LOF | 0.223 | 0.502 |
| RF, paper CV | 0.470 | 0.545 |
| RF, random CV | 0.629 | 0.671 |

Micro is higher than macro here because LOF (50% of rows) is the best-predicted class and dominates micro. Micro is only +0.04 above the always-LOF baseline under paper CV, macro is +0.25.

### Table 5 — ideas pulled from the VEP papers in `VEP papers/` (not yet run)
| idea | source | status here |
|---|---|---|
| Type-1 / type-2 circularity: exclude same-position variants and report per-gene or gene-balanced metrics | Livesey et al., Genome Biol (guidelines) | type 1 = our gene+position probe; type 2 = our gene one-hot; per-gene report not done |
| Paralog + deep-ortholog conservation (paralog-conserved sites drive GOF calls) | Bosselmann 2022/2023 (K/Na channels) | our conservation uses only human+mouse+rat (near-identical), so it is a very weak signal; deep MSA + CHRN paralog alignment not done |
| Real stability ddG: LOF is destabilising, GOF/dominant-negative mostly is not | Gerasimavicius 2022 (cited in Livesey) | only a hydrophobicity x burial proxy was tried; ThermoMPNN/FoldX never run |
| Task-similarity multi-task learning across channels | Bosselmann 2022 | family-conditioning (slicing data) was negative; kernel multi-task pooling not tried |
| Patient phenotype terms (HPO) as input | Bosselmann 2023 | our `pathology` column is a study proxy; test only under paper CV |
| Neutral labels in the literature are often later disproven | Bromberg 2024 | consistent with NNE being noisy and assay-defined |
| Published 3-class K-channel CV: balanced accuracy 0.72, AU-ROC 0.76 (random nested CV, no paper grouping described) | Bosselmann 2022 | ours: balanced accuracy 0.64 random, 0.48 paper |

### Takeaways
- ENaC's own splitter does not group by paper; its README headline is a position-grouped number. That is evidence for our concern, not against ENaC's code (grouping by position is a legitimate, weaker control).
- NNE collapses because it has no positional signature across papers: neighbours in other papers share the NNE label only 25% of the time (chance), and NNE comes in batches within papers. GOF and LOF cluster at the same sites across papers, so they survive paper CV.
- Micro-F1 overstates skill on imbalanced data when the majority class is easy. Report macro-F1 as primary with micro-F1, balanced accuracy, MCC and the always-LOF baseline next to it.
"""
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells.append(nbformat.v4.new_markdown_cell(md))
nbformat.write(nb, "results.ipynb")
print("ok", len(nb.cells))
