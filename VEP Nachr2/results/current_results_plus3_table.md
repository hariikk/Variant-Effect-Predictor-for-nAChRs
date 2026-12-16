| CV | arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p-value (vs 82 base) |
|---|---|---|---|---|---|---|---|---|
| random 5-fold | 82 base features | 0.6767 (sd 0.007) | 0.7017 | 0.7017 | 0.628 | 0.777 | 0.624 |  |
| random 5-fold | + sequence-neighbour block (Run 54) | 0.6950 (sd 0.011) | 0.7199 | 0.7199 | 0.652 | 0.793 | 0.640 | 0.000 |
| random 5-fold | + 3-D neighbour block (Run 66) = full model | 0.7004 (sd 0.010) | 0.7240 | 0.7240 | 0.659 | 0.794 | 0.648 | 0.000 |
| random 5-fold | full + provenance columns (Run 67) | 0.7184 (sd 0.010) | 0.7397 | 0.7397 | 0.687 | 0.802 | 0.666 | 0.000 |
| paper-grouped | 82 base features | 0.5104 (sd 0.008) | 0.5562 | 0.5562 | 0.399 | 0.689 | 0.443 |  |
| paper-grouped | + sequence-neighbour block (Run 54) | 0.4943 (sd 0.009) | 0.5432 | 0.5432 | 0.368 | 0.673 | 0.442 | 1.000 |
| paper-grouped | + 3-D neighbour block (Run 66) = full model | 0.5074 (sd 0.009) | 0.5533 | 0.5533 | 0.376 | 0.678 | 0.468 | 0.818 |
| paper-grouped | full + provenance columns (Run 67) | 0.5491 (sd 0.018) | 0.5881 | 0.5881 | 0.479 | 0.701 | 0.467 | 0.000 |
| leave-one-subunit-out | 82 base features | 0.5019 (sd 0.005) | 0.5285 | 0.5285 | 0.442 | 0.629 | 0.435 |  |
| leave-one-subunit-out | + sequence-neighbour block (Run 54) | 0.4833 (sd 0.008) | 0.5017 | 0.5017 | 0.456 | 0.588 | 0.406 | 1.000 |
| leave-one-subunit-out | + 3-D neighbour block (Run 66) = full model | 0.4758 (sd 0.007) | 0.4856 | 0.4856 | 0.419 | 0.559 | 0.450 | 1.000 |
| leave-one-subunit-out | full + provenance columns (Run 67) | 0.5260 (sd 0.006) | 0.5419 | 0.5419 | 0.500 | 0.621 | 0.457 | 0.000 |

provenance vs full (paired, one-sided, macro):
random +0.0181 p=0.0000 seeds better 10/10
paper +0.0416 p=0.0000 seeds better 10/10
gene +0.0502 p=0.0000 seeds better 10/10

full vs base82 (paired two-sided, macro):
random +0.0236 two-sided p=0.0000
paper -0.0030 two-sided p=0.3645
gene -0.0261 two-sided p=0.0000
