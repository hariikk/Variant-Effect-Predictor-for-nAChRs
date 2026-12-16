# Final evaluation and ablation - plus8 (859 rows, 10 seeds)

Model: ExtraTrees (500 trees, balanced_subsample, min_samples_leaf 2). Splits: random 5-fold; paper-grouped 5-fold (StratifiedGroupKFold on the paper/variant key); leave-one-subunit-out (split fixed, seeds vary the model). Every row is predicted once out-of-fold. p-values pair seeds on the same splits; row-bootstrap intervals are wider than seed variation suggests (see the CI table), so treat p < 0.05 as a hint, not proof.

## 1. Headline (four arms, three CV protocols)

**Headline - random 5-fold** (reference: base82; p = paired t-test over seeds on macro-F1, one-sided greater; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| base82 | 0.6989 (0.011) | 0.7135 | 0.7135 | 0.661 | 0.776 | 0.660 | 0.553 |  |  |  |
| base82+seq | 0.7035 (0.009) | 0.7185 | 0.7185 | 0.666 | 0.779 | 0.665 | 0.560 | +0.0047 | 0.1188 | 0.1208 |
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 | +0.0060 | 0.0604 | 0.1208 |
| full+provenance | 0.7287 (0.009) | 0.7417 | 0.7417 | 0.707 | 0.790 | 0.690 | 0.596 | +0.0298 | 0.0000 | 0.0001 |

**Headline - paper-grouped** (reference: base82; p = paired t-test over seeds on macro-F1, one-sided greater; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| base82 | 0.5291 (0.009) | 0.5538 | 0.5538 | 0.419 | 0.660 | 0.508 | 0.300 |  |  |  |
| base82+seq | 0.5039 (0.011) | 0.5315 | 0.5315 | 0.369 | 0.642 | 0.500 | 0.263 | -0.0252 | 1.0000 | 1.0000 |
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 | -0.0282 | 1.0000 | 1.0000 |
| full+provenance | 0.5377 (0.010) | 0.5620 | 0.5620 | 0.481 | 0.651 | 0.481 | 0.310 | +0.0086 | 0.0131 | 0.0394 |

**Headline - leave-one-subunit-out** (reference: base82; p = paired t-test over seeds on macro-F1, one-sided greater; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| base82 | 0.5349 (0.006) | 0.5520 | 0.5520 | 0.490 | 0.635 | 0.480 | 0.306 |  |  |  |
| base82+seq | 0.5187 (0.007) | 0.5261 | 0.5261 | 0.515 | 0.571 | 0.470 | 0.297 | -0.0161 | 0.9999 | 1.0000 |
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 | -0.0345 | 1.0000 | 1.0000 |
| full+provenance | 0.5289 (0.008) | 0.5354 | 0.5354 | 0.547 | 0.553 | 0.487 | 0.313 | -0.0059 | 0.9211 | 1.0000 |

## 2. All metrics for the headline arms (mean over seeds)

| CV | arm | macro-F1 | micro-F1 | accuracy | weighted-F1 | balanced acc | MCC | kappa | ROC-AUC (OvR) | PR-AUC (OvR) | log-loss | LOF P / R | NNE P / R | GOF P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random 5-fold | base82 | 0.6989 | 0.7135 | 0.7135 | 0.7127 | 0.6965 | 0.5532 | 0.5529 | 0.8540 | 0.7617 | 0.725 | 0.76 / 0.79 | 0.66 / 0.66 | 0.68 / 0.64 |
| random 5-fold | base82+seq | 0.7035 | 0.7185 | 0.7185 | 0.7171 | 0.7001 | 0.5601 | 0.5596 | 0.8616 | 0.7708 | 0.712 | 0.76 / 0.80 | 0.67 / 0.66 | 0.69 / 0.64 |
| random 5-fold | full | 0.7049 | 0.7198 | 0.7198 | 0.7184 | 0.7014 | 0.5620 | 0.5615 | 0.8631 | 0.7727 | 0.709 | 0.76 / 0.80 | 0.68 / 0.66 | 0.69 / 0.64 |
| random 5-fold | full+provenance | 0.7287 | 0.7417 | 0.7417 | 0.7400 | 0.7235 | 0.5957 | 0.5947 | 0.8799 | 0.7961 | 0.672 | 0.76 / 0.82 | 0.72 / 0.69 | 0.73 / 0.66 |
| paper-grouped | base82 | 0.5291 | 0.5538 | 0.5538 | 0.5502 | 0.5276 | 0.3005 | 0.3000 | 0.6930 | 0.5507 | 0.988 | 0.64 / 0.69 | 0.43 / 0.41 | 0.53 / 0.49 |
| paper-grouped | base82+seq | 0.5039 | 0.5315 | 0.5315 | 0.5252 | 0.5037 | 0.2632 | 0.2621 | 0.6833 | 0.5335 | 0.985 | 0.61 / 0.68 | 0.40 / 0.35 | 0.52 / 0.49 |
| paper-grouped | full | 0.5009 | 0.5270 | 0.5270 | 0.5221 | 0.5007 | 0.2580 | 0.2573 | 0.6817 | 0.5294 | 0.987 | 0.61 / 0.67 | 0.40 / 0.36 | 0.50 / 0.48 |
| paper-grouped | full+provenance | 0.5377 | 0.5620 | 0.5620 | 0.5581 | 0.5334 | 0.3105 | 0.3091 | 0.7174 | 0.5666 | 0.944 | 0.62 / 0.68 | 0.47 / 0.49 | 0.55 / 0.43 |
| leave-one-subunit-out | base82 | 0.5349 | 0.5520 | 0.5520 | 0.5531 | 0.5340 | 0.3062 | 0.3054 | 0.7121 | 0.5659 | 0.957 | 0.65 / 0.62 | 0.46 / 0.53 | 0.51 / 0.45 |
| leave-one-subunit-out | base82+seq | 0.5187 | 0.5261 | 0.5261 | 0.5294 | 0.5284 | 0.2972 | 0.2859 | 0.6925 | 0.5425 | 0.999 | 0.70 / 0.48 | 0.42 / 0.66 | 0.50 / 0.44 |
| leave-one-subunit-out | full | 0.5004 | 0.5045 | 0.5045 | 0.5102 | 0.5128 | 0.2697 | 0.2610 | 0.6812 | 0.5284 | 1.015 | 0.71 / 0.45 | 0.42 / 0.59 | 0.43 / 0.50 |
| leave-one-subunit-out | full+provenance | 0.5289 | 0.5354 | 0.5354 | 0.5349 | 0.5426 | 0.3126 | 0.3005 | 0.7200 | 0.5887 | 0.978 | 0.68 / 0.47 | 0.45 / 0.70 | 0.52 / 0.46 |

## 3. Row-bootstrap 95% intervals (seed-0 out-of-fold predictions, 2000 resamples)

| CV | arm | macro-F1 | 95% CI | micro-F1 | 95% CI |
|---|---|---|---|---|---|
| random 5-fold | base82 | 0.7057 | 0.672 - 0.738 | 0.7194 | 0.688 - 0.750 |
| random 5-fold | base82+seq | 0.6922 | 0.660 - 0.724 | 0.7078 | 0.678 - 0.738 |
| random 5-fold | full | 0.7017 | 0.668 - 0.732 | 0.7159 | 0.685 - 0.744 |
| random 5-fold | full+provenance | 0.7341 | 0.703 - 0.764 | 0.7474 | 0.719 - 0.776 |
| paper-grouped | base82 | 0.5270 | 0.491 - 0.559 | 0.5506 | 0.517 - 0.582 |
| paper-grouped | base82+seq | 0.4944 | 0.459 - 0.527 | 0.5204 | 0.487 - 0.553 |
| paper-grouped | full | 0.4960 | 0.463 - 0.529 | 0.5227 | 0.490 - 0.556 |
| paper-grouped | full+provenance | 0.5258 | 0.493 - 0.559 | 0.5506 | 0.519 - 0.583 |
| leave-one-subunit-out | base82 | 0.5315 | 0.497 - 0.564 | 0.5495 | 0.517 - 0.581 |
| leave-one-subunit-out | base82+seq | 0.5176 | 0.483 - 0.552 | 0.5250 | 0.491 - 0.559 |
| leave-one-subunit-out | full | 0.4991 | 0.467 - 0.535 | 0.5029 | 0.470 - 0.538 |
| leave-one-subunit-out | full+provenance | 0.5214 | 0.487 - 0.556 | 0.5274 | 0.495 - 0.561 |

## 4. Ablation of feature groups (reference = full model, ExtraTrees)
Column groups of the 82 base features: physchem 24, substitution 3, position 1, subunit one-hot 16, species one-hot 3, conservation 3, structural 7, ESM-2 effect 2, ESM-2 PCs 16, GNM gating 3, allosteric 4. 'full' = 82 base + sequence-neighbour block + 3-D-neighbour block.

### 4a. Drop one group from full

**Drop one group from full - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| full - physchem | 0.6845 (0.015) | 0.6997 | 0.6997 | 0.645 | 0.762 | 0.646 | 0.531 | -0.0204 | 0.0003 | 0.0029 |
| full - substitution | 0.6988 (0.010) | 0.7141 | 0.7141 | 0.661 | 0.775 | 0.660 | 0.553 | -0.0061 | 0.0208 | 0.2081 |
| full - position | 0.7041 (0.010) | 0.7191 | 0.7191 | 0.666 | 0.780 | 0.666 | 0.561 | -0.0008 | 0.4154 | 1.0000 |
| full - subunit_id | 0.7015 (0.009) | 0.7165 | 0.7165 | 0.664 | 0.777 | 0.664 | 0.557 | -0.0034 | 0.1491 | 0.8947 |
| full - species_id | 0.7021 (0.009) | 0.7179 | 0.7179 | 0.665 | 0.781 | 0.661 | 0.559 | -0.0028 | 0.2141 | 1.0000 |
| full - conservation | 0.7023 (0.008) | 0.7173 | 0.7173 | 0.667 | 0.778 | 0.662 | 0.558 | -0.0026 | 0.1147 | 0.8027 |
| full - structural | 0.7061 (0.009) | 0.7211 | 0.7211 | 0.665 | 0.781 | 0.672 | 0.564 | +0.0012 | 0.5675 | 1.0000 |
| full - esm2_effect | 0.7020 (0.010) | 0.7169 | 0.7169 | 0.669 | 0.776 | 0.662 | 0.557 | -0.0029 | 0.0625 | 0.5002 |
| full - esm2_pcs | 0.6996 (0.009) | 0.7146 | 0.7146 | 0.656 | 0.777 | 0.665 | 0.554 | -0.0054 | 0.0353 | 0.3173 |
| full - gnm_gating | 0.7032 (0.009) | 0.7180 | 0.7180 | 0.667 | 0.778 | 0.665 | 0.559 | -0.0017 | 0.4076 | 1.0000 |
| full - allosteric | 0.7026 (0.010) | 0.7171 | 0.7171 | 0.667 | 0.776 | 0.665 | 0.558 | -0.0024 | 0.2436 | 1.0000 |

**Drop one group from full - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| full - physchem | 0.4723 (0.017) | 0.5016 | 0.5016 | 0.325 | 0.622 | 0.471 | 0.216 | -0.0286 | 0.0001 | 0.0007 |
| full - substitution | 0.5014 (0.009) | 0.5292 | 0.5292 | 0.370 | 0.643 | 0.491 | 0.261 | +0.0005 | 0.8320 | 1.0000 |
| full - position | 0.5050 (0.012) | 0.5310 | 0.5310 | 0.378 | 0.640 | 0.497 | 0.265 | +0.0041 | 0.2132 | 0.9235 |
| full - subunit_id | 0.5108 (0.008) | 0.5333 | 0.5333 | 0.395 | 0.632 | 0.505 | 0.268 | +0.0099 | 0.0017 | 0.0172 |
| full - species_id | 0.5089 (0.014) | 0.5327 | 0.5327 | 0.390 | 0.637 | 0.500 | 0.269 | +0.0080 | 0.0236 | 0.1653 |
| full - conservation | 0.5077 (0.009) | 0.5305 | 0.5305 | 0.391 | 0.633 | 0.499 | 0.265 | +0.0068 | 0.0028 | 0.0251 |
| full - structural | 0.4921 (0.010) | 0.5176 | 0.5176 | 0.353 | 0.627 | 0.497 | 0.243 | -0.0088 | 0.0031 | 0.0251 |
| full - esm2_effect | 0.4954 (0.013) | 0.5214 | 0.5214 | 0.361 | 0.631 | 0.493 | 0.249 | -0.0055 | 0.0331 | 0.1989 |
| full - esm2_pcs | 0.4963 (0.012) | 0.5211 | 0.5211 | 0.367 | 0.630 | 0.492 | 0.252 | -0.0046 | 0.1847 | 0.9235 |
| full - gnm_gating | 0.5012 (0.008) | 0.5276 | 0.5276 | 0.373 | 0.637 | 0.494 | 0.259 | +0.0003 | 0.8643 | 1.0000 |
| full - allosteric | 0.4995 (0.008) | 0.5264 | 0.5264 | 0.368 | 0.637 | 0.493 | 0.257 | -0.0014 | 0.3644 | 1.0000 |

**Drop one group from full - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| full - physchem | 0.4647 (0.010) | 0.4651 | 0.4651 | 0.422 | 0.515 | 0.458 | 0.229 | -0.0357 | 0.0000 | 0.0000 |
| full - substitution | 0.4865 (0.005) | 0.4902 | 0.4902 | 0.475 | 0.533 | 0.451 | 0.249 | -0.0139 | 0.0001 | 0.0007 |
| full - position | 0.4975 (0.009) | 0.5024 | 0.5024 | 0.482 | 0.557 | 0.454 | 0.265 | -0.0028 | 0.4636 | 0.4636 |
| full - subunit_id | 0.4971 (0.007) | 0.5012 | 0.5012 | 0.484 | 0.546 | 0.461 | 0.264 | -0.0033 | 0.2099 | 0.4199 |
| full - species_id | 0.4896 (0.006) | 0.4942 | 0.4942 | 0.475 | 0.544 | 0.449 | 0.253 | -0.0108 | 0.0055 | 0.0329 |
| full - conservation | 0.4953 (0.006) | 0.4990 | 0.4990 | 0.475 | 0.546 | 0.465 | 0.259 | -0.0051 | 0.0974 | 0.3898 |
| full - structural | 0.4794 (0.007) | 0.4823 | 0.4823 | 0.474 | 0.524 | 0.441 | 0.242 | -0.0209 | 0.0000 | 0.0001 |
| full - esm2_effect | 0.4875 (0.003) | 0.4909 | 0.4909 | 0.477 | 0.534 | 0.451 | 0.253 | -0.0129 | 0.0000 | 0.0001 |
| full - esm2_pcs | 0.4609 (0.007) | 0.4634 | 0.4634 | 0.462 | 0.493 | 0.427 | 0.216 | -0.0395 | 0.0000 | 0.0000 |
| full - gnm_gating | 0.4936 (0.006) | 0.4983 | 0.4983 | 0.488 | 0.545 | 0.448 | 0.261 | -0.0068 | 0.0115 | 0.0576 |
| full - allosteric | 0.4948 (0.008) | 0.4985 | 0.4985 | 0.483 | 0.542 | 0.460 | 0.262 | -0.0056 | 0.1080 | 0.3898 |

### 4b. Drop a combined group from full

**Drop a combined group from full - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| full - identity (position+subunit+species) | 0.6984 (0.008) | 0.7137 | 0.7137 | 0.660 | 0.776 | 0.658 | 0.553 | -0.0066 | 0.0048 | 0.0144 |
| full - AA properties (physchem+substitution) | 0.6827 (0.011) | 0.6978 | 0.6978 | 0.643 | 0.760 | 0.645 | 0.528 | -0.0222 | 0.0000 | 0.0001 |
| full - ESM-2 (effect+PCs) | 0.6991 (0.012) | 0.7130 | 0.7130 | 0.660 | 0.771 | 0.667 | 0.552 | -0.0058 | 0.0630 | 0.1259 |
| full - 3-D structure (structural+GNM+allosteric) | 0.7079 (0.008) | 0.7222 | 0.7222 | 0.673 | 0.779 | 0.671 | 0.565 | +0.0029 | 0.1250 | 0.1259 |

**Drop a combined group from full - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| full - identity (position+subunit+species) | 0.5147 (0.011) | 0.5359 | 0.5359 | 0.407 | 0.636 | 0.502 | 0.275 | +0.0138 | 0.0009 | 0.0024 |
| full - AA properties (physchem+substitution) | 0.4751 (0.012) | 0.5016 | 0.5016 | 0.331 | 0.619 | 0.476 | 0.218 | -0.0258 | 0.0000 | 0.0000 |
| full - ESM-2 (effect+PCs) | 0.4833 (0.013) | 0.5073 | 0.5073 | 0.353 | 0.614 | 0.483 | 0.231 | -0.0176 | 0.0008 | 0.0024 |
| full - 3-D structure (structural+GNM+allosteric) | 0.4931 (0.008) | 0.5187 | 0.5187 | 0.356 | 0.629 | 0.495 | 0.246 | -0.0078 | 0.0193 | 0.0193 |

**Drop a combined group from full - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| full - identity (position+subunit+species) | 0.4854 (0.008) | 0.4896 | 0.4896 | 0.460 | 0.547 | 0.449 | 0.246 | -0.0149 | 0.0008 | 0.0008 |
| full - AA properties (physchem+substitution) | 0.4484 (0.011) | 0.4478 | 0.4478 | 0.405 | 0.488 | 0.452 | 0.205 | -0.0520 | 0.0000 | 0.0000 |
| full - ESM-2 (effect+PCs) | 0.4327 (0.006) | 0.4336 | 0.4336 | 0.444 | 0.432 | 0.422 | 0.181 | -0.0676 | 0.0000 | 0.0000 |
| full - 3-D structure (structural+GNM+allosteric) | 0.4729 (0.006) | 0.4751 | 0.4751 | 0.483 | 0.506 | 0.430 | 0.235 | -0.0274 | 0.0000 | 0.0000 |

### 4c. Neighbour / provenance blocks

**Neighbour / provenance blocks - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| full - seq block | 0.7009 (0.012) | 0.7159 | 0.7159 | 0.660 | 0.778 | 0.665 | 0.556 | -0.0040 | 0.1772 | 0.3623 |
| blocks only (no base features) | 0.6345 (0.016) | 0.6471 | 0.6471 | 0.584 | 0.711 | 0.609 | 0.453 | -0.0705 | 0.0000 | 0.0000 |
| provenance only | 0.4590 (0.010) | 0.4836 | 0.4836 | 0.591 | 0.467 | 0.319 | 0.223 | -0.2460 | 0.0000 | 0.0000 |
| base82+seq | 0.7035 (0.009) | 0.7185 | 0.7185 | 0.666 | 0.779 | 0.665 | 0.560 | -0.0014 | 0.5411 | 0.5411 |
| base82 | 0.6989 (0.011) | 0.7135 | 0.7135 | 0.661 | 0.776 | 0.660 | 0.553 | -0.0060 | 0.1208 | 0.3623 |
| full+provenance | 0.7287 (0.009) | 0.7417 | 0.7417 | 0.707 | 0.790 | 0.690 | 0.596 | +0.0238 | 0.0000 | 0.0000 |

**Neighbour / provenance blocks - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| full - seq block | 0.5300 (0.010) | 0.5515 | 0.5515 | 0.427 | 0.653 | 0.509 | 0.301 | +0.0291 | 0.0001 | 0.0001 |
| blocks only (no base features) | 0.4091 (0.010) | 0.4178 | 0.4178 | 0.319 | 0.496 | 0.412 | 0.121 | -0.0918 | 0.0000 | 0.0000 |
| provenance only | 0.4515 (0.007) | 0.4808 | 0.4808 | 0.588 | 0.475 | 0.292 | 0.214 | -0.0494 | 0.0000 | 0.0000 |
| base82+seq | 0.5039 (0.011) | 0.5315 | 0.5315 | 0.369 | 0.642 | 0.500 | 0.263 | +0.0030 | 0.3319 | 0.3319 |
| base82 | 0.5291 (0.009) | 0.5538 | 0.5538 | 0.419 | 0.660 | 0.508 | 0.300 | +0.0282 | 0.0000 | 0.0000 |
| full+provenance | 0.5377 (0.010) | 0.5620 | 0.5620 | 0.481 | 0.651 | 0.481 | 0.310 | +0.0368 | 0.0000 | 0.0000 |

**Neighbour / provenance blocks - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| full - seq block | 0.5333 (0.004) | 0.5477 | 0.5477 | 0.488 | 0.630 | 0.482 | 0.306 | +0.0329 | 0.0000 | 0.0000 |
| blocks only (no base features) | 0.1320 (0.000) | 0.2468 | 0.2468 | 0.000 | 0.000 | 0.396 | 0.000 | -0.3684 | 0.0000 | 0.0000 |
| provenance only | 0.3736 (0.000) | 0.3912 | 0.3912 | 0.589 | 0.213 | 0.319 | 0.137 | -0.1267 | 0.0000 | 0.0000 |
| base82+seq | 0.5187 (0.007) | 0.5261 | 0.5261 | 0.515 | 0.571 | 0.470 | 0.297 | +0.0184 | 0.0000 | 0.0000 |
| base82 | 0.5349 (0.006) | 0.5520 | 0.5520 | 0.490 | 0.635 | 0.480 | 0.306 | +0.0345 | 0.0000 | 0.0000 |
| full+provenance | 0.5289 (0.008) | 0.5354 | 0.5354 | 0.547 | 0.553 | 0.487 | 0.313 | +0.0286 | 0.0000 | 0.0000 |

### 4d. Keep only one group (no neighbour blocks)

**Keep only one group (no neighbour blocks) - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| only physchem | 0.5239 (0.008) | 0.5340 | 0.5340 | 0.504 | 0.595 | 0.473 | 0.291 | -0.1811 | 0.0000 | 0.0000 |
| only substitution | 0.4769 (0.006) | 0.4846 | 0.4846 | 0.487 | 0.533 | 0.411 | 0.223 | -0.2280 | 0.0000 | 0.0000 |
| only position | 0.5538 (0.013) | 0.5679 | 0.5679 | 0.482 | 0.649 | 0.530 | 0.336 | -0.1511 | 0.0000 | 0.0000 |
| only subunit_id | 0.3757 (0.006) | 0.4407 | 0.4407 | 0.332 | 0.581 | 0.214 | 0.094 | -0.3293 | 0.0000 | 0.0000 |
| only species_id | 0.3538 (0.008) | 0.4256 | 0.4256 | 0.305 | 0.559 | 0.198 | 0.056 | -0.3511 | 0.0000 | 0.0000 |
| only conservation | 0.3544 (0.006) | 0.4183 | 0.4183 | 0.252 | 0.543 | 0.268 | 0.072 | -0.3505 | 0.0000 | 0.0000 |
| only structural | 0.5732 (0.012) | 0.5896 | 0.5896 | 0.487 | 0.675 | 0.557 | 0.369 | -0.1318 | 0.0000 | 0.0000 |
| only esm2_effect | 0.4806 (0.008) | 0.5043 | 0.5043 | 0.503 | 0.593 | 0.346 | 0.241 | -0.2243 | 0.0000 | 0.0000 |
| only esm2_pcs | 0.6146 (0.012) | 0.6258 | 0.6258 | 0.550 | 0.693 | 0.601 | 0.421 | -0.0903 | 0.0000 | 0.0000 |
| only gnm_gating | 0.5823 (0.011) | 0.5937 | 0.5937 | 0.510 | 0.670 | 0.567 | 0.378 | -0.1226 | 0.0000 | 0.0000 |
| only allosteric | 0.4901 (0.014) | 0.4948 | 0.4948 | 0.468 | 0.541 | 0.462 | 0.244 | -0.2148 | 0.0000 | 0.0000 |
| only identity (position+subunit+species) | 0.6181 (0.009) | 0.6370 | 0.6370 | 0.595 | 0.721 | 0.539 | 0.438 | -0.0868 | 0.0000 | 0.0000 |
| only AA properties (physchem+substitution) | 0.5171 (0.013) | 0.5276 | 0.5276 | 0.498 | 0.590 | 0.464 | 0.280 | -0.1878 | 0.0000 | 0.0000 |
| only ESM-2 (effect+PCs) | 0.6348 (0.011) | 0.6476 | 0.6476 | 0.575 | 0.718 | 0.611 | 0.454 | -0.0701 | 0.0000 | 0.0000 |
| only 3-D structure (structural+GNM+allosteric) | 0.6094 (0.008) | 0.6249 | 0.6249 | 0.531 | 0.703 | 0.594 | 0.418 | -0.0955 | 0.0000 | 0.0000 |
| base82 | 0.6989 (0.011) | 0.7135 | 0.7135 | 0.661 | 0.776 | 0.660 | 0.553 | -0.0060 | 0.1208 | 0.1208 |

**Keep only one group (no neighbour blocks) - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| only physchem | 0.4443 (0.005) | 0.4556 | 0.4556 | 0.390 | 0.538 | 0.405 | 0.174 | -0.0566 | 0.0000 | 0.0000 |
| only substitution | 0.4309 (0.005) | 0.4425 | 0.4425 | 0.385 | 0.524 | 0.383 | 0.155 | -0.0700 | 0.0000 | 0.0000 |
| only position | 0.4256 (0.010) | 0.4248 | 0.4248 | 0.345 | 0.475 | 0.457 | 0.140 | -0.0753 | 0.0000 | 0.0000 |
| only subunit_id | 0.2669 (0.009) | 0.2789 | 0.2789 | 0.249 | 0.358 | 0.194 | -0.091 | -0.2340 | 0.0000 | 0.0000 |
| only species_id | 0.3284 (0.006) | 0.3597 | 0.3597 | 0.304 | 0.456 | 0.225 | -0.014 | -0.1725 | 0.0000 | 0.0000 |
| only conservation | 0.2851 (0.007) | 0.3392 | 0.3392 | 0.110 | 0.442 | 0.303 | -0.011 | -0.2158 | 0.0000 | 0.0000 |
| only structural | 0.4649 (0.007) | 0.4786 | 0.4786 | 0.391 | 0.559 | 0.444 | 0.199 | -0.0360 | 0.0000 | 0.0000 |
| only esm2_effect | 0.4197 (0.009) | 0.4458 | 0.4458 | 0.477 | 0.526 | 0.257 | 0.159 | -0.0812 | 0.0000 | 0.0000 |
| only esm2_pcs | 0.4926 (0.008) | 0.5058 | 0.5058 | 0.421 | 0.594 | 0.462 | 0.238 | -0.0083 | 0.0015 | 0.0034 |
| only gnm_gating | 0.4263 (0.010) | 0.4334 | 0.4334 | 0.337 | 0.509 | 0.432 | 0.136 | -0.0746 | 0.0000 | 0.0000 |
| only allosteric | 0.4486 (0.008) | 0.4554 | 0.4554 | 0.442 | 0.499 | 0.404 | 0.182 | -0.0523 | 0.0000 | 0.0000 |
| only identity (position+subunit+species) | 0.3966 (0.021) | 0.4221 | 0.4221 | 0.264 | 0.562 | 0.363 | 0.119 | -0.1043 | 0.0000 | 0.0000 |
| only AA properties (physchem+substitution) | 0.4424 (0.007) | 0.4546 | 0.4546 | 0.387 | 0.537 | 0.403 | 0.170 | -0.0585 | 0.0000 | 0.0000 |
| only ESM-2 (effect+PCs) | 0.5125 (0.007) | 0.5278 | 0.5278 | 0.453 | 0.618 | 0.466 | 0.272 | +0.0116 | 0.0011 | 0.0034 |
| only 3-D structure (structural+GNM+allosteric) | 0.4937 (0.011) | 0.5118 | 0.5118 | 0.427 | 0.600 | 0.454 | 0.240 | -0.0072 | 0.0089 | 0.0089 |
| base82 | 0.5291 (0.009) | 0.5538 | 0.5538 | 0.419 | 0.660 | 0.508 | 0.300 | +0.0282 | 0.0000 | 0.0001 |

**Keep only one group (no neighbour blocks) - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| only physchem | 0.4987 (0.003) | 0.5047 | 0.5047 | 0.483 | 0.550 | 0.463 | 0.254 | -0.0017 | 0.3359 | 0.3359 |
| only substitution | 0.4524 (0.003) | 0.4586 | 0.4586 | 0.442 | 0.504 | 0.412 | 0.183 | -0.0480 | 0.0000 | 0.0000 |
| only position | 0.4378 (0.004) | 0.4444 | 0.4444 | 0.384 | 0.516 | 0.413 | 0.164 | -0.0626 | 0.0000 | 0.0000 |
| only subunit_id | 0.2044 (0.063) | 0.3222 | 0.3222 | 0.454 | 0.127 | 0.032 | 0.007 | -0.2959 | 0.0000 | 0.0000 |
| only species_id | 0.3126 (0.000) | 0.3341 | 0.3341 | 0.305 | 0.422 | 0.211 | -0.042 | -0.1878 | 0.0000 | 0.0000 |
| only conservation | 0.3562 (0.003) | 0.4123 | 0.4123 | 0.252 | 0.538 | 0.278 | 0.061 | -0.1441 | 0.0000 | 0.0000 |
| only structural | 0.4891 (0.003) | 0.5007 | 0.5007 | 0.448 | 0.572 | 0.448 | 0.235 | -0.0112 | 0.0000 | 0.0002 |
| only esm2_effect | 0.4144 (0.004) | 0.4462 | 0.4462 | 0.476 | 0.534 | 0.233 | 0.155 | -0.0860 | 0.0000 | 0.0000 |
| only esm2_pcs | 0.4625 (0.007) | 0.4745 | 0.4745 | 0.435 | 0.549 | 0.404 | 0.204 | -0.0378 | 0.0000 | 0.0000 |
| only gnm_gating | 0.4459 (0.006) | 0.4654 | 0.4654 | 0.360 | 0.559 | 0.418 | 0.160 | -0.0545 | 0.0000 | 0.0000 |
| only allosteric | 0.4410 (0.003) | 0.4460 | 0.4460 | 0.438 | 0.480 | 0.406 | 0.173 | -0.0593 | 0.0000 | 0.0000 |
| only identity (position+subunit+species) | 0.4018 (0.006) | 0.4163 | 0.4163 | 0.291 | 0.496 | 0.418 | 0.118 | -0.0986 | 0.0000 | 0.0000 |
| only AA properties (physchem+substitution) | 0.4944 (0.003) | 0.5022 | 0.5022 | 0.479 | 0.555 | 0.449 | 0.247 | -0.0059 | 0.0031 | 0.0094 |
| only ESM-2 (effect+PCs) | 0.4871 (0.004) | 0.5013 | 0.5013 | 0.448 | 0.589 | 0.425 | 0.241 | -0.0133 | 0.0004 | 0.0014 |
| only 3-D structure (structural+GNM+allosteric) | 0.4923 (0.006) | 0.5063 | 0.5063 | 0.443 | 0.583 | 0.451 | 0.236 | -0.0080 | 0.0060 | 0.0120 |
| base82 | 0.5349 (0.006) | 0.5520 | 0.5520 | 0.490 | 0.635 | 0.480 | 0.306 | +0.0345 | 0.0000 | 0.0000 |

### 4e. Cumulative forward addition (no neighbour blocks)

**Cumulative forward addition (no neighbour blocks) - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| cumulative to substitution | 0.5171 (0.013) | 0.5276 | 0.5276 | 0.498 | 0.590 | 0.464 | 0.280 | -0.1878 | 0.0000 | 0.0000 |
| cumulative to position | 0.5658 (0.009) | 0.5793 | 0.5793 | 0.550 | 0.646 | 0.501 | 0.354 | -0.1391 | 0.0000 | 0.0000 |
| cumulative to subunit_id | 0.6217 (0.008) | 0.6353 | 0.6353 | 0.597 | 0.698 | 0.570 | 0.436 | -0.0832 | 0.0000 | 0.0000 |
| cumulative to species_id | 0.6245 (0.005) | 0.6382 | 0.6382 | 0.600 | 0.701 | 0.573 | 0.441 | -0.0804 | 0.0000 | 0.0000 |
| cumulative to conservation | 0.6335 (0.006) | 0.6473 | 0.6473 | 0.612 | 0.709 | 0.580 | 0.454 | -0.0715 | 0.0000 | 0.0000 |
| cumulative to structural | 0.6679 (0.008) | 0.6800 | 0.6800 | 0.631 | 0.736 | 0.636 | 0.504 | -0.0371 | 0.0000 | 0.0000 |
| cumulative to esm2_effect | 0.6706 (0.008) | 0.6849 | 0.6849 | 0.632 | 0.750 | 0.630 | 0.511 | -0.0343 | 0.0000 | 0.0000 |
| cumulative to esm2_pcs | 0.7006 (0.009) | 0.7146 | 0.7146 | 0.662 | 0.775 | 0.665 | 0.555 | -0.0044 | 0.2607 | 0.5213 |
| cumulative to gnm_gating | 0.7041 (0.009) | 0.7182 | 0.7182 | 0.665 | 0.778 | 0.668 | 0.560 | -0.0008 | 0.8190 | 0.8190 |
| base82 | 0.6989 (0.011) | 0.7135 | 0.7135 | 0.661 | 0.776 | 0.660 | 0.553 | -0.0060 | 0.1208 | 0.3623 |

**Cumulative forward addition (no neighbour blocks) - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| cumulative to substitution | 0.4424 (0.007) | 0.4546 | 0.4546 | 0.387 | 0.537 | 0.403 | 0.170 | -0.0585 | 0.0000 | 0.0000 |
| cumulative to position | 0.4693 (0.006) | 0.4822 | 0.4822 | 0.427 | 0.557 | 0.424 | 0.208 | -0.0316 | 0.0000 | 0.0000 |
| cumulative to subunit_id | 0.4754 (0.009) | 0.4903 | 0.4903 | 0.410 | 0.575 | 0.441 | 0.220 | -0.0256 | 0.0000 | 0.0002 |
| cumulative to species_id | 0.4777 (0.010) | 0.4934 | 0.4934 | 0.400 | 0.582 | 0.451 | 0.222 | -0.0232 | 0.0003 | 0.0009 |
| cumulative to conservation | 0.4797 (0.008) | 0.4998 | 0.4998 | 0.383 | 0.598 | 0.458 | 0.228 | -0.0212 | 0.0003 | 0.0009 |
| cumulative to structural | 0.5124 (0.008) | 0.5321 | 0.5321 | 0.410 | 0.624 | 0.503 | 0.274 | +0.0115 | 0.0014 | 0.0014 |
| cumulative to esm2_effect | 0.5209 (0.008) | 0.5416 | 0.5416 | 0.416 | 0.640 | 0.507 | 0.289 | +0.0200 | 0.0000 | 0.0001 |
| cumulative to esm2_pcs | 0.5287 (0.007) | 0.5516 | 0.5516 | 0.423 | 0.654 | 0.508 | 0.298 | +0.0278 | 0.0000 | 0.0000 |
| cumulative to gnm_gating | 0.5277 (0.008) | 0.5515 | 0.5515 | 0.417 | 0.658 | 0.508 | 0.298 | +0.0268 | 0.0001 | 0.0003 |
| base82 | 0.5291 (0.009) | 0.5538 | 0.5538 | 0.419 | 0.660 | 0.508 | 0.300 | +0.0282 | 0.0000 | 0.0001 |

**Cumulative forward addition (no neighbour blocks) - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| cumulative to substitution | 0.4944 (0.003) | 0.5022 | 0.5022 | 0.479 | 0.555 | 0.449 | 0.247 | -0.0059 | 0.0031 | 0.0031 |
| cumulative to position | 0.5140 (0.002) | 0.5224 | 0.5224 | 0.523 | 0.570 | 0.449 | 0.277 | +0.0137 | 0.0000 | 0.0001 |
| cumulative to subunit_id | 0.5290 (0.004) | 0.5395 | 0.5395 | 0.508 | 0.606 | 0.473 | 0.301 | +0.0287 | 0.0000 | 0.0000 |
| cumulative to species_id | 0.5269 (0.004) | 0.5382 | 0.5382 | 0.519 | 0.602 | 0.460 | 0.297 | +0.0266 | 0.0000 | 0.0000 |
| cumulative to conservation | 0.5269 (0.006) | 0.5412 | 0.5412 | 0.519 | 0.618 | 0.444 | 0.299 | +0.0265 | 0.0000 | 0.0000 |
| cumulative to structural | 0.5352 (0.004) | 0.5454 | 0.5454 | 0.490 | 0.610 | 0.506 | 0.304 | +0.0349 | 0.0000 | 0.0000 |
| cumulative to esm2_effect | 0.5377 (0.004) | 0.5499 | 0.5499 | 0.490 | 0.622 | 0.502 | 0.309 | +0.0374 | 0.0000 | 0.0000 |
| cumulative to esm2_pcs | 0.5293 (0.003) | 0.5458 | 0.5458 | 0.483 | 0.629 | 0.476 | 0.298 | +0.0289 | 0.0000 | 0.0000 |
| cumulative to gnm_gating | 0.5319 (0.005) | 0.5497 | 0.5497 | 0.483 | 0.636 | 0.477 | 0.302 | +0.0316 | 0.0000 | 0.0000 |
| base82 | 0.5349 (0.006) | 0.5520 | 0.5520 | 0.490 | 0.635 | 0.480 | 0.306 | +0.0345 | 0.0000 | 0.0000 |

## 5. Learner comparison and baselines (same features and splits)

**Learners - random 5-fold** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.7049 (0.010) | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |  |  |  |
| full [RF] | 0.6928 (0.009) | 0.7099 | 0.7099 | 0.651 | 0.774 | 0.653 | 0.545 | -0.0121 | 0.0003 | 0.0005 |
| full [CB] | 0.6771 (0.014) | 0.6910 | 0.6910 | 0.637 | 0.754 | 0.640 | 0.520 | -0.0278 | 0.0006 | 0.0006 |
| full [LR] | 0.6184 (0.012) | 0.6320 | 0.6320 | 0.585 | 0.703 | 0.568 | 0.434 | -0.0865 | 0.0000 | 0.0000 |
| full [GENEMAJ] | 0.3232 (0.011) | 0.4715 | 0.4715 | 0.272 | 0.634 | 0.064 | 0.109 | -0.3817 | 0.0000 | 0.0000 |
| full [MAJ] | 0.2078 (0.000) | 0.4529 | 0.4529 | 0.000 | 0.623 | 0.000 | 0.000 | -0.4971 | 0.0000 | 0.0000 |

**Learners - paper-grouped** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5009 (0.007) | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |  |  |  |
| full [RF] | 0.5102 (0.009) | 0.5343 | 0.5343 | 0.403 | 0.635 | 0.494 | 0.267 | +0.0093 | 0.0023 | 0.0023 |
| full [CB] | 0.4796 (0.010) | 0.4939 | 0.4939 | 0.378 | 0.594 | 0.467 | 0.226 | -0.0213 | 0.0001 | 0.0002 |
| full [LR] | 0.4437 (0.004) | 0.4650 | 0.4650 | 0.317 | 0.589 | 0.426 | 0.184 | -0.0572 | 0.0000 | 0.0000 |
| full [GENEMAJ] | 0.2977 (0.012) | 0.4232 | 0.4232 | 0.187 | 0.605 | 0.102 | 0.028 | -0.2032 | 0.0000 | 0.0000 |
| full [MAJ] | 0.2078 (0.000) | 0.4529 | 0.4529 | 0.000 | 0.623 | 0.000 | 0.000 | -0.2931 | 0.0000 | 0.0000 |

**Learners - leave-one-subunit-out** (reference: full; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.5004 (0.005) | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |  |  |  |
| full [RF] | 0.5091 (0.007) | 0.5187 | 0.5187 | 0.500 | 0.574 | 0.453 | 0.274 | +0.0087 | 0.0086 | 0.0086 |
| full [CB] | 0.4665 (0.011) | 0.4729 | 0.4729 | 0.408 | 0.541 | 0.450 | 0.228 | -0.0339 | 0.0000 | 0.0000 |
| full [LR] | 0.3862 (0.000) | 0.3865 | 0.3865 | 0.384 | 0.378 | 0.397 | 0.129 | -0.1141 | 0.0000 | 0.0000 |
| full [GENEMAJ] | 0.2078 (0.000) | 0.4529 | 0.4529 | 0.000 | 0.623 | 0.000 | 0.000 | -0.2926 | 0.0000 | 0.0000 |
| full [MAJ] | 0.2078 (0.000) | 0.4529 | 0.4529 | 0.000 | 0.623 | 0.000 | 0.000 | -0.2926 | 0.0000 | 0.0000 |

## 6. Training-species ablation (test rows = human only)

**Species - random 5-fold** (reference: train all species -> test human; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| train human only -> test human | 0.7019 (0.009) | 0.7179 | 0.7179 | 0.659 | 0.774 | 0.673 | 0.555 | -0.0020 | 0.5771 | 0.5771 |
| train human+mouse -> test human | 0.7117 (0.008) | 0.7262 | 0.7262 | 0.669 | 0.781 | 0.686 | 0.569 | +0.0078 | 0.0048 | 0.0143 |
| train human+rat -> test human | 0.6956 (0.010) | 0.7141 | 0.7141 | 0.666 | 0.771 | 0.650 | 0.546 | -0.0083 | 0.0464 | 0.0929 |
| train all species -> test human | 0.7039 (0.010) | 0.7215 | 0.7215 | 0.666 | 0.780 | 0.666 | 0.559 |  |  |  |

**Species - paper-grouped** (reference: train all species -> test human; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| train human only -> test human | 0.5409 (0.012) | 0.5840 | 0.5840 | 0.377 | 0.718 | 0.527 | 0.346 | -0.0117 | 0.0010 | 0.0020 |
| train human+mouse -> test human | 0.5564 (0.016) | 0.5899 | 0.5899 | 0.424 | 0.702 | 0.544 | 0.352 | +0.0039 | 0.2705 | 0.2705 |
| train human+rat -> test human | 0.5324 (0.018) | 0.5789 | 0.5789 | 0.364 | 0.714 | 0.519 | 0.336 | -0.0202 | 0.0004 | 0.0012 |
| train all species -> test human | 0.5526 (0.013) | 0.5888 | 0.5888 | 0.415 | 0.706 | 0.537 | 0.348 |  |  |  |

**Species - leave-one-subunit-out** (reference: train all species -> test human; p = paired t-test over seeds on macro-F1, two-sided; Holm-adjusted in last column)

| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| train human only -> test human | 0.4979 (0.008) | 0.5272 | 0.5272 | 0.336 | 0.645 | 0.513 | 0.311 | -0.0350 | 0.0000 | 0.0000 |
| train human+mouse -> test human | 0.5117 (0.009) | 0.5279 | 0.5279 | 0.396 | 0.631 | 0.509 | 0.307 | -0.0212 | 0.0001 | 0.0001 |
| train human+rat -> test human | 0.5267 (0.011) | 0.5369 | 0.5369 | 0.463 | 0.618 | 0.499 | 0.321 | -0.0062 | 0.1458 | 0.1458 |
| train all species -> test human | 0.5329 (0.005) | 0.5394 | 0.5394 | 0.476 | 0.610 | 0.512 | 0.324 |  |  |  |

## 7. Data-cleaning ablation (headline arms on each table version; test rows differ between versions)

| version | CV | arm | rows | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|
| plus5 (original) | random 5-fold | full | 950 | 0.7061 | 0.7264 | 0.7264 | 0.680 | 0.790 | 0.648 | 0.567 |
| plus5 (original) | random 5-fold | full+provenance | 950 | 0.7244 | 0.7427 | 0.7427 | 0.707 | 0.799 | 0.667 | 0.593 |
| plus5 (original) | paper-grouped | full | 950 | 0.5023 | 0.5409 | 0.5409 | 0.383 | 0.663 | 0.461 | 0.269 |
| plus5 (original) | paper-grouped | full+provenance | 950 | 0.5652 | 0.6009 | 0.6009 | 0.510 | 0.703 | 0.482 | 0.362 |
| plus5 (original) | leave-one-subunit-out | full | 950 | 0.4678 | 0.4889 | 0.4889 | 0.382 | 0.602 | 0.419 | 0.228 |
| plus5 (original) | leave-one-subunit-out | full+provenance | 950 | 0.5338 | 0.5579 | 0.5579 | 0.513 | 0.664 | 0.424 | 0.316 |
| plus7 (+12 label fixes) | random 5-fold | full | 950 | 0.7075 | 0.7267 | 0.7267 | 0.685 | 0.789 | 0.648 | 0.569 |
| plus7 (+12 label fixes) | random 5-fold | full+provenance | 950 | 0.7306 | 0.7472 | 0.7472 | 0.725 | 0.797 | 0.670 | 0.601 |
| plus7 (+12 label fixes) | paper-grouped | full | 950 | 0.4968 | 0.5322 | 0.5322 | 0.393 | 0.654 | 0.443 | 0.260 |
| plus7 (+12 label fixes) | paper-grouped | full+provenance | 950 | 0.5551 | 0.5895 | 0.5895 | 0.508 | 0.692 | 0.466 | 0.347 |
| plus7 (+12 label fixes) | leave-one-subunit-out | full | 950 | 0.4607 | 0.4682 | 0.4682 | 0.407 | 0.555 | 0.421 | 0.222 |
| plus7 (+12 label fixes) | leave-one-subunit-out | full+provenance | 950 | 0.5102 | 0.5242 | 0.5242 | 0.498 | 0.607 | 0.426 | 0.280 |
| plus7r (+12 fixes +15 relabels) | random 5-fold | full | 950 | 0.6993 | 0.7162 | 0.7162 | 0.678 | 0.775 | 0.644 | 0.555 |
| plus7r (+12 fixes +15 relabels) | random 5-fold | full+provenance | 950 | 0.7292 | 0.7432 | 0.7432 | 0.721 | 0.789 | 0.677 | 0.597 |
| plus7r (+12 fixes +15 relabels) | paper-grouped | full | 950 | 0.5032 | 0.5342 | 0.5342 | 0.408 | 0.650 | 0.451 | 0.269 |
| plus7r (+12 fixes +15 relabels) | paper-grouped | full+provenance | 950 | 0.5614 | 0.5880 | 0.5880 | 0.529 | 0.676 | 0.479 | 0.351 |
| plus7r (+12 fixes +15 relabels) | leave-one-subunit-out | full | 950 | 0.4651 | 0.4703 | 0.4703 | 0.444 | 0.541 | 0.409 | 0.221 |
| plus7r (+12 fixes +15 relabels) | leave-one-subunit-out | full+provenance | 950 | 0.5050 | 0.5192 | 0.5192 | 0.519 | 0.580 | 0.416 | 0.271 |
| plus7d (+12 fixes, 91 rows dropped) | random 5-fold | full | 859 | 0.7106 | 0.7278 | 0.7278 | 0.673 | 0.790 | 0.669 | 0.572 |
| plus7d (+12 fixes, 91 rows dropped) | random 5-fold | full+provenance | 859 | 0.7315 | 0.7468 | 0.7468 | 0.712 | 0.798 | 0.684 | 0.601 |
| plus7d (+12 fixes, 91 rows dropped) | paper-grouped | full | 859 | 0.4959 | 0.5305 | 0.5305 | 0.342 | 0.649 | 0.496 | 0.257 |
| plus7d (+12 fixes, 91 rows dropped) | paper-grouped | full+provenance | 859 | 0.5378 | 0.5668 | 0.5668 | 0.464 | 0.663 | 0.486 | 0.312 |
| plus7d (+12 fixes, 91 rows dropped) | leave-one-subunit-out | full | 859 | 0.5027 | 0.5102 | 0.5102 | 0.466 | 0.582 | 0.460 | 0.273 |
| plus7d (+12 fixes, 91 rows dropped) | leave-one-subunit-out | full+provenance | 859 | 0.5377 | 0.5458 | 0.5458 | 0.544 | 0.585 | 0.485 | 0.321 |
| plus8 (all cleaning) | random 5-fold | full | 859 | 0.7049 | 0.7198 | 0.7198 | 0.669 | 0.780 | 0.666 | 0.562 |
| plus8 (all cleaning) | random 5-fold | full+provenance | 859 | 0.7287 | 0.7417 | 0.7417 | 0.707 | 0.790 | 0.690 | 0.596 |
| plus8 (all cleaning) | paper-grouped | full | 859 | 0.5009 | 0.5270 | 0.5270 | 0.374 | 0.637 | 0.492 | 0.258 |
| plus8 (all cleaning) | paper-grouped | full+provenance | 859 | 0.5377 | 0.5620 | 0.5620 | 0.481 | 0.651 | 0.481 | 0.310 |
| plus8 (all cleaning) | leave-one-subunit-out | full | 859 | 0.5004 | 0.5045 | 0.5045 | 0.487 | 0.552 | 0.462 | 0.270 |
| plus8 (all cleaning) | leave-one-subunit-out | full+provenance | 859 | 0.5289 | 0.5354 | 0.5354 | 0.547 | 0.553 | 0.487 | 0.313 |

## 8. Same test rows, different training labels (core test rows only; paired over seeds vs original plus5 labels)

| CV | arm | training labels | test rows | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | p-value (vs plus5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random 5-fold | full | plus5 (original) | 832 | 0.7155 (0.013) | 0.7319 | 0.7319 | 0.680 | 0.790 | 0.676 | 0.578 |  |
| random 5-fold | full | plus7 (12 corrections) | 832 | 0.7152 (0.011) | 0.7309 | 0.7309 | 0.679 | 0.788 | 0.679 | 0.577 | 0.5444 |
| random 5-fold | full | plus8 (cleaned) | 832 | 0.7099 (0.009) | 0.7269 | 0.7269 | 0.667 | 0.792 | 0.671 | 0.572 | 0.9433 |
| random 5-fold | full+provenance | plus5 (original) | 832 | 0.7365 (0.012) | 0.7511 | 0.7511 | 0.711 | 0.802 | 0.697 | 0.608 |  |
| random 5-fold | full+provenance | plus7 (12 corrections) | 832 | 0.7398 (0.012) | 0.7535 | 0.7535 | 0.715 | 0.802 | 0.702 | 0.612 | 0.0696 |
| random 5-fold | full+provenance | plus8 (cleaned) | 832 | 0.7371 (0.011) | 0.7523 | 0.7523 | 0.714 | 0.805 | 0.693 | 0.610 | 0.3834 |
| paper-grouped | full | plus5 (original) | 832 | 0.5058 (0.009) | 0.5434 | 0.5434 | 0.368 | 0.665 | 0.484 | 0.275 |  |
| paper-grouped | full | plus7 (12 corrections) | 832 | 0.5120 (0.010) | 0.5476 | 0.5476 | 0.393 | 0.669 | 0.474 | 0.283 | 0.0209 |
| paper-grouped | full | plus8 (cleaned) | 832 | 0.5273 (0.011) | 0.5583 | 0.5583 | 0.416 | 0.677 | 0.489 | 0.305 | 0.0000 |
| paper-grouped | full+provenance | plus5 (original) | 832 | 0.5641 (0.010) | 0.5972 | 0.5972 | 0.494 | 0.698 | 0.500 | 0.359 |  |
| paper-grouped | full+provenance | plus7 (12 corrections) | 832 | 0.5684 (0.009) | 0.5998 | 0.5998 | 0.513 | 0.697 | 0.495 | 0.365 | 0.1052 |
| paper-grouped | full+provenance | plus8 (cleaned) | 832 | 0.5732 (0.006) | 0.6020 | 0.6020 | 0.522 | 0.697 | 0.501 | 0.371 | 0.0066 |
| leave-one-subunit-out | full | plus5 (original) | 832 | 0.4750 (0.011) | 0.4981 | 0.4981 | 0.369 | 0.617 | 0.439 | 0.243 |  |
| leave-one-subunit-out | full | plus7 (12 corrections) | 832 | 0.4667 (0.004) | 0.4763 | 0.4763 | 0.390 | 0.566 | 0.444 | 0.233 | 0.9659 |
| leave-one-subunit-out | full | plus8 (cleaned) | 832 | 0.4998 (0.005) | 0.5036 | 0.5036 | 0.474 | 0.552 | 0.473 | 0.271 | 0.0000 |
| leave-one-subunit-out | full+provenance | plus5 (original) | 832 | 0.5346 (0.010) | 0.5577 | 0.5577 | 0.495 | 0.664 | 0.445 | 0.316 |  |
| leave-one-subunit-out | full+provenance | plus7 (12 corrections) | 832 | 0.5110 (0.006) | 0.5232 | 0.5232 | 0.478 | 0.603 | 0.451 | 0.279 | 0.9999 |
| leave-one-subunit-out | full+provenance | plus8 (cleaned) | 832 | 0.5292 (0.009) | 0.5345 | 0.5345 | 0.535 | 0.558 | 0.494 | 0.316 | 0.8435 |

## 9. Confusion matrices (mean over seeds, rows = true, columns = predicted; order LOF, NNE, GOF)

**random 5-fold - full**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 311.7 | 45.6 | 31.7 |
| NNE | 58.7 | 170.3 | 29.0 |
| GOF | 40.3 | 35.4 | 136.3 |

**random 5-fold - full+provenance**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 318.7 | 41.0 | 29.3 |
| NNE | 55.5 | 179.0 | 23.5 |
| GOF | 44.1 | 28.5 | 139.4 |

**paper-grouped - full**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 259.1 | 90.0 | 39.9 |
| NNE | 105.7 | 91.6 | 60.7 |
| GOF | 59.9 | 50.1 | 102.0 |

**paper-grouped - full+provenance**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 266.2 | 85.0 | 37.8 |
| NNE | 95.3 | 125.9 | 36.8 |
| GOF | 66.9 | 54.4 | 90.7 |

**leave-one-subunit-out - full**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 176.3 | 139.9 | 72.8 |
| NNE | 40.7 | 151.7 | 65.6 |
| GOF | 33.0 | 73.6 | 105.4 |

**leave-one-subunit-out - full+provenance**

| true \ pred | LOF | NNE | GOF |
|---|---|---|---|
| LOF | 181.2 | 152.2 | 55.6 |
| NNE | 41.6 | 181.4 | 35.0 |
| GOF | 42.9 | 71.8 | 97.3 |
