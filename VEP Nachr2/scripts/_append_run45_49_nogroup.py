# -*- coding: utf-8 -*-
import nbformat
c1 = """## Run 45 — New feature blocks: deep conservation, paralogs, ThermoMPNN ΔΔG (random-fold CV, 763 deduplicated rows)

763 rows = the 799 loaded rows after removing exact duplicate variants (LOF 383 / NNE 186 / GOF 194). "Random CV" = ordinary stratified 5-fold, the protocol of Runs 26–44. "Leave-one-gene-out" = whole genes held out. micro-F1 (= accuracy) is reported next to macro-F1; the always-LOF baseline is macro 0.223 / micro 0.502.

New feature blocks:
- `orth_*` (10): ~140–260 vertebrate orthologs per gene (Ensembl Compara), aligned to the human protein; Henikoff-weighted wt/mutant frequency, column entropy, log-odds, BLOSUM profile score, gap fraction, non-mammal-only frequencies, ±4 window conservation.
- `par_*` (7): the same statistics over 45 human cys-loop paralogs (other CHRN, GABA-A, GlyR, 5-HT3), identity-weighted.
- ddG (4): ThermoMPNN site-saturation ΔΔG on the project's PDB chains (single-chain context, GPU; 92% of rows covered).

### Table 1 — deep conservation and paralog features, random CV, 5 seeds, nested-Optuna pipeline (10 trials)
| arm | model | macro-F1 | Δ macro vs 82-feature baseline (paired p) |
|---|---|---:|---:|
| 82-feature baseline | RF | 0.6281 | — |
| + deep orth | RF | 0.6181 | -0.0099 (p=0.99) |
| + paralog | RF | 0.6262 | -0.0019 (p=0.70) |
| + deep orth + paralog | RF | 0.6207 | -0.0074 (p=0.81) |
| replace old conservation | RF | 0.6193 | -0.0087 (p=0.95) |
| 82-feature baseline | CatBoost | 0.6255 | — |
| + deep orth | CatBoost | 0.6217 | -0.0038 (p=0.74) |
| + paralog | CatBoost | 0.6285 | +0.0030 (p=0.20) |
| + deep orth + paralog | CatBoost | 0.6266 | +0.0011 (p=0.37) |
| replace old conservation | CatBoost | 0.6288 | +0.0033 (p=0.25) |

### Table 2 — ThermoMPNN ΔΔG by class (positive = destabilising)
| class | n | mean ΔΔG | median ΔΔG |
|---|---:|---:|---:|
| LOF | 356 | 0.658 | 0.496 |
| No net effect | 170 | 0.329 | 0.234 |
| GOF | 177 | 0.495 | 0.411 |

LOF vs NNE differ (Mann-Whitney p = 5e-6); LOF vs GOF p = 0.09. This is the expected stability pattern (LOF destabilises, NNE does not), but as a feature it adds almost nothing (Run 47 Table 2).

### Takeaways (Run 45)
- Deep orthologs add nothing (RF −0.010, CatBoost −0.004). Paralog features are flat (RF −0.002, CatBoost +0.003, both ns). 140–260-species conservation is no better than the old human/mouse/rat conservation because conservation is a pathogenicity signal, and the earlier runs already showed direction is orthogonal to pathogenicity.
- ΔΔG separates LOF from NNE, but that information is largely already carried by position + ESM-2.
"""
c2 = """## Run 46 — The tuning protocol, not the features, was the bottleneck (random CV and leave-one-gene-out)

Replacing the nested Optuna search (10 trials, wide spaces) by a fixed or small a-priori grid over regularised tree ensembles raises every score. The inner loop of the small grid picks the config on training rows only, so these numbers are unbiased by that choice.

### Table 1 — nested small-grid selection, 10 seeds (seeds 0–9)
| model family | CV | macro-F1 | micro-F1 | F1 LOF | F1 NNE | F1 GOF |
|---|---|---:|---:|---:|---:|---:|
| RF (min_samples_leaf 1/3/5/8) | random | 0.6289 | 0.6644 | 0.752 | 0.571 | 0.564 |
| CatBoost (4 configs) | random | 0.6353 | 0.6588 | 0.738 | 0.591 | 0.577 |
| **ExtraTrees (8 configs)** | random | **0.6588** | **0.6856** | 0.760 | 0.626 | 0.589 |
| Soft vote CB+ET+RF | random | 0.6384 | 0.6628 | 0.742 | 0.596 | 0.577 |
| **ExtraTrees (8 configs)** | leave-one-gene-out | **0.5471** | **0.5696** | 0.645 | 0.520 | 0.477 |
| Soft vote CB+ET+RF | leave-one-gene-out | 0.5239 | 0.5473 | 0.628 | 0.469 | 0.475 |

### Table 2 — ExtraTrees inside the official nested-Optuna pipeline (registry model `extra_trees`, 10 seeds, 10 trials)
| CV | features | macro-F1 | micro-F1 | MCC | F1 LOF | F1 NNE | F1 GOF |
|---|---|---:|---:|---:|---:|---:|---:|
| random | 82 base | 0.6533 | 0.6790 | 0.4858 | 0.751 | 0.621 | 0.588 |
| random | 82 + ddG | 0.6571 | 0.6835 | 0.4928 | 0.757 | 0.624 | 0.590 |
| leave-one-gene-out | 82 base | 0.5238 | 0.5587 | 0.3012 | 0.624 | 0.494 | 0.453 |
| leave-one-gene-out | 82 + ddG | 0.5305 | 0.5650 | 0.3106 | 0.627 | 0.499 | 0.465 |

Same pipeline with the older models (10 seeds): RF 0.628 / CatBoost 0.625 (random), RF 0.479 / CatBoost 0.499 (leave-one-gene-out). Optuna-tuned ExtraTrees still trails fixed ExtraTrees (0.646 random, 0.546 leave-one-gene-out), so Optuna's tuning itself costs about 0.01–0.02 on 763 rows.

### Table 3 — model-family sweep, fixed regularised defaults, 5 seeds (macro-F1)
| model | leave-one-gene-out | random CV |
|---|---:|---:|
| ET msl2 | 0.5346 | 0.6658 |
| ET msl3 1500 trees | 0.5428 | 0.6455 |
| ET msl5 | 0.5461 | 0.6313 |
| ET msl3 (reference) | 0.5442 | 0.6469 |
| ET msl3, max_features 0.3 | 0.5392 | 0.6561 |
| LightGBM (regularised, balanced) | 0.5093 | 0.6302 |
| XGBoost (regularised, balanced) | 0.4994 | 0.6311 |
| HistGradientBoosting (balanced) | 0.4864 | 0.6292 |
| Logistic regression C=0.05 (balanced) | 0.4966 | 0.6042 |
| SVM-RBF C=1 (balanced) | 0.4922 | 0.6273 |
| SVM-RBF C=5 (balanced) | 0.4684 | 0.6372 |
| MLP (32 units, α=1e-2) | 0.4724 | 0.6167 |
| Logistic regression C=0.5 (balanced) | 0.4697 | 0.5857 |
| kNN k=15 | 0.4113 | 0.5880 |

### Table 4 — post-hoc per-class decision multipliers (chosen on out-of-fold probabilities of the training rows only; 10 seeds, fixed models)
| model | CV | macro (no weights) | macro (weights) | Δ (paired p) | micro | NNE F1 |
|---|---|---:|---:|---:|---:|---:|
| RF 300 trees, balanced_subsample | leave-one-gene-out | 0.4631 | 0.4976 | +0.0345 (p<0.001) | 0.5287 → 0.5195 | 0.338 → 0.435 |
| RF 300 trees, balanced_subsample | random | 0.6279 | 0.6368 | +0.0089 (p<0.001) | 0.6704 → 0.6645 | 0.563 → 0.589 |
| CatBoost 300 it, depth 6, Balanced | leave-one-gene-out | 0.4986 | 0.5001 | +0.0015 (p=0.30) | 0.5260 → 0.5191 | 0.409 → 0.449 |
| CatBoost 300 it, depth 6, Balanced | random | 0.6381 | 0.6321 | -0.0060 (p=0.99) | 0.6623 → 0.6552 | 0.593 → 0.593 |

### Takeaways (Run 46)
- Small-grid ExtraTrees is the best simple model: random 0.659 (micro 0.686), leave-one-gene-out 0.547 (micro 0.570). That is +0.03 over nested-Optuna RF/CatBoost in random CV and +0.05–0.07 in leave-one-gene-out.
- Every regularised tree ensemble (ET, LightGBM, XGBoost, CatBoost) beats LogReg, SVM, MLP and kNN; ExtraTrees is best in both protocols.
- Decision multipliers rescue a plain RF (+0.035 leave-one-gene-out, +0.009 random, NNE F1 +0.03 to +0.10) but do nothing for CatBoost and are not needed once ExtraTrees is used. micro-F1 drops slightly (−0.006 to −0.009) because weights trade LOF accuracy for NNE recall.
- Optuna's search space (learning rate down to 1e-3 with 50 iterations, RF depth ≤ 8) plus a noisy ~600-row inner objective probably picks worse models than a sensible default; this was not isolated.
"""
c3 = """## Run 47 — Feature ablations on fixed ExtraTrees, universal position, binary GOF vs LOF, headline table (random CV and leave-one-gene-out)

### Table 1 — ExtraTrees (min_samples_leaf 3) feature arms, 10 seeds. Exploratory: many arms, treat single p-values with care.
Random CV:
| arm | macro-F1 | micro-F1 | NNE F1 | Δ vs baseline (paired p) |
|---|---:|---:|---:|---:|
| 82-feature baseline | 0.6463 | 0.6713 | 0.612 | — |
| + GO + tissue + PPI | 0.6549 | 0.6779 | 0.615 | +0.0086 (p=0.002) |
| + PPI | 0.6544 | 0.6780 | 0.617 | +0.0081 (p<0.001) |
| + GO | 0.6534 | 0.6767 | 0.613 | +0.0071 (p=0.003) |
| + tissue | 0.6503 | 0.6744 | 0.611 | +0.0040 (p=0.004) |
| + ddG | 0.6479 | 0.6726 | 0.615 | +0.0016 (p=0.17) |
| + paralog | 0.6446 | 0.6712 | 0.613 | -0.0017 (p=0.84) |
| + deep orth | 0.6418 | 0.6674 | 0.607 | -0.0045 (p=0.99) |
| + paralog + orth | 0.6427 | 0.6693 | 0.613 | -0.0036 (p=0.99) |
| replace conservation (deep 17) | 0.6446 | 0.6701 | 0.612 | -0.0017 (p=0.86) |
| drop conservation | 0.6396 | 0.6645 | 0.601 | -0.0067 (p=0.006) |
| drop gating | 0.6412 | 0.6661 | 0.609 | -0.0051 (p=0.022) |
| drop substitution | 0.6389 | 0.6637 | 0.599 | -0.0074 (p<0.001) |
| drop ESM-2 scores | 0.6411 | 0.6659 | 0.605 | -0.0052 (p=0.008) |
| drop ESM embeddings | 0.6373 | 0.6628 | 0.601 | -0.0090 (p=0.003) |
| drop allosteric interaction | 0.6439 | 0.6683 | 0.609 | -0.0024 (p=0.019) |
| drop physicochemical | 0.6470 | 0.6658 | 0.619 | +0.0007 (p=0.61) |
| drop structural core | 0.6561 | 0.6807 | 0.623 | +0.0098 (p=0.999) |
| **drop positional** | 0.5864 | 0.6189 | 0.503 | **-0.0599** (p<0.001) |

Leave-one-gene-out:
| arm | macro-F1 | micro-F1 | NNE F1 | Δ vs baseline (paired p) |
|---|---:|---:|---:|---:|
| 82-feature baseline | 0.5457 | 0.5692 | 0.507 | — |
| + GO + tissue + PPI | 0.5618 | 0.5910 | 0.526 | +0.0162 (p<0.001) |
| + PPI | 0.5632 | 0.5877 | 0.521 | +0.0175 (p<0.001) |
| + GO | 0.5541 | 0.5843 | 0.514 | +0.0084 (p=0.005) |
| + tissue | 0.5443 | 0.5708 | 0.513 | -0.0014 (p=0.71) |
| + ddG | 0.5434 | 0.5670 | 0.501 | -0.0022 (p=0.86) |
| + paralog | 0.5412 | 0.5668 | 0.511 | -0.0045 (p=0.93) |
| + deep orth | 0.5321 | 0.5578 | 0.495 | -0.0135 (p=1.0) |
| + paralog + orth | 0.5278 | 0.5552 | 0.493 | -0.0179 (p=1.0) |
| replace conservation (deep 17) | 0.5253 | 0.5509 | 0.470 | -0.0204 (p=1.0) |
| drop conservation | 0.5230 | 0.5468 | 0.452 | -0.0226 (p<0.001) |
| drop gating | 0.5290 | 0.5499 | 0.496 | -0.0166 (p<0.001) |
| drop substitution | 0.5443 | 0.5676 | 0.512 | -0.0014 (p=0.28) |
| drop ESM-2 scores | 0.5387 | 0.5611 | 0.501 | -0.0070 (p=0.004) |
| drop ESM embeddings | 0.5445 | 0.5672 | 0.507 | -0.0012 (p=0.26) |
| drop allosteric interaction | 0.5373 | 0.5604 | 0.499 | -0.0084 (p<0.001) |
| drop physicochemical | 0.5711 | 0.5924 | 0.558 | +0.0254 (p=1.0, i.e. dropping helps) |
| drop structural core | 0.5350 | 0.5588 | 0.508 | -0.0107 (p=0.001) |
| **drop positional** | 0.4761 | 0.5079 | 0.370 | **-0.0696** (p<0.001) |

(For the "drop" arms a small p-value means dropping hurts significantly; for "+" arms it means the addition helps. Values near 1.0 mean the opposite direction.)

### Table 2 — pruned feature set (drop 3-species conservation + 7 core-structure features = 72 features), fixed ExtraTrees, 10 + 10 seeds
| CV | feature set | macro (seeds 0–9) | macro (seeds 10–19) | micro (20 seeds) |
|---|---|---:|---:|---:|
| random | all 82 | 0.6463 | 0.6575 | 0.6756 |
| random | drop cons + struct (72) | 0.6484 | 0.6525 | 0.6737 |
| random | drop cons + struct + allosteric | 0.6494 | 0.6529 | 0.6739 |
| random | core: positional + subst + ESM emb + ESM-2 + gating | 0.6443 | 0.6487 | 0.6661 |
| leave-one-gene-out | all 82 | 0.5457 | 0.5409 | 0.5669 |
| leave-one-gene-out | drop cons + struct (72) | 0.5335 | 0.5332 | 0.5545 |
| leave-one-gene-out | drop cons + struct + allosteric | 0.5301 | 0.5347 | 0.5537 |
| leave-one-gene-out | drop cons + struct + physicochemical | 0.5531 | 0.5513 | 0.5736 |
| leave-one-gene-out | core: positional + subst + ESM emb + ESM-2 + gating | 0.5494 | 0.5486 | 0.5699 |

Pruning is neutral under random CV and slightly hurts leave-one-gene-out (−0.008 to −0.012): conservation and core structure are what let the model say something about a gene it has never seen.

### Table 3 — universal (CHRNA7-frame) position coordinate, fixed ExtraTrees
Each variant's position is mapped to CHRNA7 numbering through the Compara paralog alignment, so the same structural site in different subunits gets the same number (e.g. the M2 9′ leucine); added as one numeric feature (plus a 5-residue bin).
| CV | feature set | macro (seeds 0–9) | macro (seeds 10–19) |
|---|---|---:|---:|
| random | 82 base | 0.6463 | 0.6575 |
| random | 82 + upos | 0.6440 | 0.6537 |
| random | 72 base | 0.6484 | 0.6525 |
| random | 72 + upos | 0.6514 | 0.6550 |
| random | 72 + upos + upos_bin(5) | 0.6456 | 0.6513 |
| leave-one-gene-out | 82 base | 0.5457 | 0.5409 |
| leave-one-gene-out | 82 + upos | 0.5392 | 0.5410 |
| leave-one-gene-out | 72 base | 0.5335 | 0.5332 |
| leave-one-gene-out | 72 + upos | 0.5284 | 0.5281 |
| leave-one-gene-out | 72 + upos + upos_bin(5) | 0.5277 | 0.5290 |

No gain: about ±0.004 under random CV, −0.004 to −0.007 under leave-one-gene-out.

### Table 4 — species flag (human/mouse/rat one-hot), fixed RF, 5 seeds, random CV
| features | macro-F1 | micro-F1 | F1 LOF | F1 NNE | F1 GOF |
|---|---:|---:|---:|---:|---:|
| 82 features (species included) | 0.629 | 0.671 | 0.755 | 0.569 | 0.564 |
| 79 features (species dropped) | 0.609 | 0.656 | 0.748 | 0.520 | 0.558 |

The species flag is worth ≈ +0.02 macro-F1, mostly through NNE (+0.05); rat rows are 49% NNE, mouse 31%, human 16%. Mapping to human positions works; the flag only carries the label-share difference.

### Table 5 — binary GOF vs LOF (NNE rows removed), fixed ExtraTrees, 10 seeds
| CV / model | AUROC | balanced acc. | MCC | macro-F1 |
|---|---:|---:|---:|---:|
| random / binary | 0.838 | 0.743 | 0.484 | 0.742 |
| random / 3-class → binary | 0.843 | 0.749 | 0.495 | 0.747 |
| leave-one-gene-out / binary | 0.740 | 0.642 | 0.280 | 0.640 |
| leave-one-gene-out / 3-class → binary | 0.734 | 0.658 | 0.315 | 0.658 |

"3-class → binary" scores the 3-class model on the same effect rows through P(GOF)/(P(GOF)+P(LOF)).

### Table 6 — headline numbers, fixed ExtraTrees (no tuning), 20 seeds, 95% bootstrap CI over rows (random) or genes (leave-one-gene-out)
| setting | macro-F1 [95% CI] | micro-F1 [95% CI] | MCC | balanced acc. | F1 LOF | F1 NNE | F1 GOF |
|---|---:|---:|---:|---:|---:|---:|---:|
| leave-one-gene-out (82 features) | 0.543 [0.494, 0.597] | 0.567 [0.514, 0.619] | 0.317 | 0.548 | 0.646 | 0.506 | 0.478 |
| random folds (82 features) | 0.652 [0.620, 0.681] | 0.676 [0.647, 0.704] | 0.484 | 0.655 | 0.750 | 0.619 | 0.587 |
| always predict LOF (baseline) | 0.223 | 0.502 | 0.000 | 0.333 | 0.668 | 0.000 | 0.000 |

micro-F1 is always higher than macro-F1 here because LOF (50% of rows) is the best-predicted class and dominates micro; the always-LOF baseline already scores 0.502 micro but only 0.223 macro, so macro is the number that shows real skill (+0.43 above baseline in random CV, +0.32 leave-one-gene-out), micro is only +0.17 / +0.07 above it.

### Takeaways (Run 47)
- Positional features (gene identity + normalised position) are the dominant group: dropping them costs 0.060 (random) and 0.070 (leave-one-gene-out), 5–10× more than any other group.
- GO / tissue / PPI help consistently in both protocols (+0.009 random, +0.016 leave-one-gene-out), confirming Run 42. PPI alone is as good as all three together.
- Deep orthologs, paralogs, ΔΔG, universal position: no useful effect in either protocol; deep-ortholog and paralog blocks are mildly harmful for an unseen gene (−0.01 to −0.02).
- For direction alone (GOF vs LOF), AUROC is 0.84 (random) and 0.74 (leave-one-gene-out), balanced accuracy 0.74 / 0.64.
"""
nb = nbformat.read("results.ipynb", as_version=4)
for t in (c1, c2, c3): nb.cells.append(nbformat.v4.new_markdown_cell(t))
nbformat.write(nb, "results.ipynb"); print(len(nb.cells))
