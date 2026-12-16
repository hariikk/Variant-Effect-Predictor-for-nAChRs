| CV | arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p-value (vs 82 base) |
|---|---|---|---|---|---|---|---|---|
| random 5-fold | 82 base features | 0.6861 (sd 0.009) | 0.7074 | 0.7074 | 0.652 | 0.777 | 0.629 |  |
| random 5-fold | + sequence-neighbour block (Run 54) | 0.7038 (sd 0.010) | 0.7247 | 0.7247 | 0.673 | 0.792 | 0.647 | 0.000 |
| random 5-fold | + 3-D neighbour block (Run 66) = full model | 0.7061 (sd 0.012) | 0.7264 | 0.7264 | 0.680 | 0.790 | 0.648 | 0.000 |
| random 5-fold | full + provenance columns (Run 67) | 0.7244 (sd 0.010) | 0.7427 | 0.7427 | 0.707 | 0.799 | 0.667 | 0.000 |
| paper-grouped | 82 base features | 0.5216 (sd 0.007) | 0.5561 | 0.5561 | 0.429 | 0.667 | 0.468 |  |
| paper-grouped | + sequence-neighbour block (Run 54) | 0.4906 (sd 0.008) | 0.5323 | 0.5323 | 0.369 | 0.661 | 0.442 | 1.000 |
| paper-grouped | + 3-D neighbour block (Run 66) = full model | 0.5023 (sd 0.009) | 0.5409 | 0.5409 | 0.383 | 0.663 | 0.461 | 0.999 |
| paper-grouped | full + provenance columns (Run 67) | 0.5652 (sd 0.011) | 0.6009 | 0.6009 | 0.510 | 0.703 | 0.482 | 0.000 |
| leave-one-subunit-out | 82 base features | 0.5301 (sd 0.004) | 0.5564 | 0.5564 | 0.501 | 0.646 | 0.443 |  |
| leave-one-subunit-out | + sequence-neighbour block (Run 54) | 0.5037 (sd 0.006) | 0.5241 | 0.5241 | 0.492 | 0.613 | 0.406 | 1.000 |
| leave-one-subunit-out | + 3-D neighbour block (Run 66) = full model | 0.4678 (sd 0.010) | 0.4889 | 0.4889 | 0.382 | 0.602 | 0.419 | 1.000 |
| leave-one-subunit-out | full + provenance columns (Run 67) | 0.5338 (sd 0.009) | 0.5579 | 0.5579 | 0.513 | 0.664 | 0.424 | 0.116 |

provenance vs full (paired, one-sided, macro):
random +0.0183 p=0.0000 seeds better 10/10
paper +0.0629 p=0.0000 seeds better 10/10
gene +0.0659 p=0.0000 seeds better 10/10

full vs base82 (paired two-sided, macro):
random +0.0200 two-sided p=0.0002
paper -0.0193 two-sided p=0.0017
gene -0.0622 two-sided p=0.0000
