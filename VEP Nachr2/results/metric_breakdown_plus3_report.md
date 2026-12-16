
=== worked example: full|random, seed 0 ===
confusion matrix (rows = true, cols = predicted)
| true \ pred | LOF | NNE | GOF | row total (support) |
|---|---|---|---|---|
| LOF | 375 | 49 | 32 | 456 |
| NNE | 53 | 167 | 29 | 249 |
| GOF | 56 | 40 | 142 | 238 |
| col total | 484 | 256 | 203 | 943 |

| class | support | TP | FP | FN | precision = TP/(TP+FP) | recall = TP/(TP+FN) | F1 = 2PR/(P+R) | share = support/N |
|---|---|---|---|---|---|---|---|---|
| LOF | 456 | 375 | 109 | 81 | 0.7748 | 0.8224 | 0.7979 | 0.4836 |
| NNE | 249 | 167 | 89 | 82 | 0.6523 | 0.6707 | 0.6614 | 0.2641 |
| GOF | 238 | 142 | 61 | 96 | 0.6995 | 0.5966 | 0.6440 | 0.2524 |

sum TP 684, sum FP 259, sum FN 259, N 943
micro P = 684/(684+259) = 0.7253; micro R = 684/(684+259) = 0.7253; micro-F1 = 0.7253; accuracy = 0.7253
macro-F1 = (0.7979 + 0.6614 + 0.6440)/3 = 0.7011
weighted-F1 = 0.4836x0.7979 + 0.2641x0.6614 + 0.2524x0.6440 = 0.7230
sklearn check: macro 0.7011 micro 0.7253 weighted 0.7230

=== worked example: full|paper, seed 0 ===
confusion matrix (rows = true, cols = predicted)
| true \ pred | LOF | NNE | GOF | row total (support) |
|---|---|---|---|---|
| LOF | 316 | 49 | 91 | 456 |
| NNE | 104 | 78 | 67 | 249 |
| GOF | 75 | 40 | 123 | 238 |
| col total | 495 | 167 | 281 | 943 |

| class | support | TP | FP | FN | precision = TP/(TP+FP) | recall = TP/(TP+FN) | F1 = 2PR/(P+R) | share = support/N |
|---|---|---|---|---|---|---|---|---|
| LOF | 456 | 316 | 179 | 140 | 0.6384 | 0.6930 | 0.6646 | 0.4836 |
| NNE | 249 | 78 | 89 | 171 | 0.4671 | 0.3133 | 0.3750 | 0.2641 |
| GOF | 238 | 123 | 158 | 115 | 0.4377 | 0.5168 | 0.4740 | 0.2524 |

sum TP 517, sum FP 426, sum FN 426, N 943
micro P = 517/(517+426) = 0.5483; micro R = 517/(517+426) = 0.5483; micro-F1 = 0.5483; accuracy = 0.5483
macro-F1 = (0.6646 + 0.3750 + 0.4740)/3 = 0.5045
weighted-F1 = 0.4836x0.6646 + 0.2641x0.3750 + 0.2524x0.4740 = 0.5400
sklearn check: macro 0.5045 micro 0.5483 weighted 0.5400

=== 10-seed mean per class (full model) ===

full|random
| class | support | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| LOF | 456 | 374.3 | 112.1 | 81.7 | 0.770 | 0.821 | 0.794 |
| NNE | 249 | 162.5 | 81.7 | 86.5 | 0.666 | 0.653 | 0.659 |
| GOF | 238 | 145.9 | 66.5 | 92.1 | 0.687 | 0.613 | 0.648 |
macro 0.7004 | micro 0.7240 | weighted 0.7216

full|paper
| class | support | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| LOF | 456 | 321.9 | 171.3 | 134.1 | 0.653 | 0.706 | 0.678 |
| NNE | 249 | 79.0 | 92.1 | 170.0 | 0.462 | 0.317 | 0.376 |
| GOF | 238 | 120.9 | 157.8 | 117.1 | 0.434 | 0.508 | 0.468 |
macro 0.5074 | micro 0.5533 | weighted 0.5454

full|gene
| class | support | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| LOF | 456 | 214.2 | 96.5 | 241.8 | 0.690 | 0.470 | 0.559 |
| NNE | 249 | 109.0 | 162.7 | 140.0 | 0.401 | 0.438 | 0.419 |
| GOF | 238 | 134.7 | 225.9 | 103.3 | 0.374 | 0.566 | 0.450 |
macro 0.4758 | micro 0.4856 | weighted 0.4943

=== variation table (10-seed means; p = paired one-sided on macro-F1 vs 82 base of the same CV) ===
| CV | arm | macro-F1 | micro-F1 | accuracy | weighted-F1 | NNE-F1 | LOF-F1 | GOF-F1 | weighted - macro | micro - macro | p-value |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random 5-fold | 82 base | 0.6767 | 0.7017 | 0.7017 | 0.6994 | 0.628 | 0.777 | 0.624 | +0.0227 | +0.0250 |  |
| random 5-fold | + seq block | 0.6950 | 0.7199 | 0.7199 | 0.7172 | 0.652 | 0.793 | 0.640 | +0.0223 | +0.0250 | 0.000 |
| random 5-fold | full (+ 3-D block) | 0.7004 | 0.7240 | 0.7240 | 0.7216 | 0.659 | 0.794 | 0.648 | +0.0212 | +0.0236 | 0.000 |
| random 5-fold | full + provenance | 0.7184 | 0.7397 | 0.7397 | 0.7374 | 0.687 | 0.802 | 0.666 | +0.0190 | +0.0212 | 0.000 |
| paper-grouped | 82 base | 0.5104 | 0.5562 | 0.5562 | 0.5505 | 0.399 | 0.689 | 0.443 | +0.0400 | +0.0458 |  |
| paper-grouped | + seq block | 0.4943 | 0.5432 | 0.5432 | 0.5340 | 0.368 | 0.673 | 0.442 | +0.0397 | +0.0489 | 1.000 |
| paper-grouped | full (+ 3-D block) | 0.5074 | 0.5533 | 0.5533 | 0.5454 | 0.376 | 0.678 | 0.468 | +0.0380 | +0.0459 | 0.818 |
| paper-grouped | full + provenance | 0.5491 | 0.5881 | 0.5881 | 0.5833 | 0.479 | 0.701 | 0.467 | +0.0342 | +0.0390 | 0.000 |
| leave-one-subunit-out | 82 base | 0.5019 | 0.5285 | 0.5285 | 0.5304 | 0.442 | 0.629 | 0.435 | +0.0286 | +0.0267 |  |
| leave-one-subunit-out | + seq block | 0.4833 | 0.5017 | 0.5017 | 0.5073 | 0.456 | 0.588 | 0.406 | +0.0240 | +0.0184 | 1.000 |
| leave-one-subunit-out | full (+ 3-D block) | 0.4758 | 0.4856 | 0.4856 | 0.4943 | 0.419 | 0.559 | 0.450 | +0.0185 | +0.0098 | 1.000 |
| leave-one-subunit-out | full + provenance | 0.5260 | 0.5419 | 0.5419 | 0.5477 | 0.500 | 0.621 | 0.457 | +0.0216 | +0.0158 | 0.000 |

class shares of the table: LOF 0.484, NNE 0.264, GOF 0.252
