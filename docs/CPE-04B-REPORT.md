# CPE-04b Fresh Fifth-League Holdout Ligue 1 Replication Report

> Fresh unseen fifth-league holdout: protocol docs/CPE-04B-PROTOCOL.md was frozen before any Ligue 1 metrics were inspected. Collective calibration passed but Brier bootstrap CI crossed zero; NOT CONFIRMED, nothing promoted.

## Protocol
- CPE-04 (exploratory), see `docs/CPE-04-PROTOCOL.md`
- Model: linear mixture or logarithmic pool of Elo, Dixon-Coles and form+Elo logistic, then temperature, then shrinkage to train base rates
- Grid: weights simplex step 0.25 plus equal, gamma 0.5..1.5 step 0.1, alpha 0..0.30 step 0.05
- Selection: validation log loss only, ties to earliest candidate in grid order; thresholds: ECE<=0.03 and no n>=30 bin gap>0.10; bootstrap 2000 resamples, seed 20270101
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `4875f8db01b35b837893e862d872d44b4d987fcf5e0c113822be10f76eab9462`, rows 3652, exclusions 0
- Splits: train 1900, validation 1140, test 612

## Selected parameters

- elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- dixon_coles: {'rho': 0.0, 'half_life_days': 1095, 'smoothing': 5.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- form_logistic: {'l2': 0.1, 'max_iter': 400, 'lr': 0.5}
- Aggregation family: linear
- Weights (elo, dixon_coles, form_logistic): [1.0, 0.0, 0.0]
- Gamma: 0.80; alpha: 0.00
- Collective validation log loss: 1.0410

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1140 | 0.6594 | 1.0871 | 0.4096 | 0.0449 |
| elo | 1140 | 0.6284 | 1.0449 | 0.4746 | 0.0398 |
| dixon_coles | 1140 | 0.6332 | 1.0540 | 0.4596 | 0.0604 |
| form_logistic | 1140 | 0.6379 | 1.0582 | 0.4456 | 0.0436 |
| collective | 1140 | 0.6256 | 1.0410 | 0.4746 | 0.0225 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6516 | 1.0761 | 0.4297 | 0.0248 |
| elo | 612 | 0.6455 | 1.0680 | 0.4477 | 0.0492 |
| dixon_coles | 612 | 0.6467 | 1.0713 | 0.4444 | 0.0410 |
| form_logistic | 612 | 0.6531 | 1.0811 | 0.4379 | 0.0414 |
| collective | 612 | 0.6442 | 1.0663 | 0.4477 | 0.0234 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 127 | 0.3611 | 0.4252 |
| 0.4-0.5 | 325 | 0.4428 | 0.4000 |
| 0.5-0.6 | 119 | 0.5457 | 0.5714 |
| 0.6-0.7 | 37 | 0.6489 | 0.5676 |
| 0.7-0.8 | 4 | 0.7421 | 0.2500 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 100 | 0.3816 | 0.3800 |
| 0.4-0.5 | 358 | 0.4524 | 0.4106 |
| 0.5-0.6 | 109 | 0.5257 | 0.5688 |
| 0.6-0.7 | 41 | 0.6646 | 0.5854 |
| 0.7-0.8 | 3 | 0.7381 | 0.3333 |
| 0.8-0.9 | 1 | 0.8440 | 0.0000 |

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 111 | 0.3841 | 0.3964 |
| 0.4-0.5 | 326 | 0.4542 | 0.4141 |
| 0.5-0.6 | 136 | 0.5512 | 0.5000 |
| 0.6-0.7 | 38 | 0.6377 | 0.5526 |
| 0.7-0.8 | 1 | 0.7238 | 0.0000 |

### collective

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 141 | 0.3594 | 0.4326 |
| 0.4-0.5 | 393 | 0.4361 | 0.4300 |
| 0.5-0.6 | 71 | 0.5529 | 0.5634 |
| 0.6-0.7 | 6 | 0.6371 | 0.6667 |
| 0.7-0.8 | 1 | 0.7015 | 0.0000 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00616 | [-0.00702, +0.01926] | fail |
| dixon_coles | +0.00488 | [-0.00695, +0.01707] | fail |
| form_logistic | -0.00151 | [-0.01336, +0.01102] | fail |
| collective | +0.00740 | [-0.00400, +0.01864] | pass |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Confirmation decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic: criteria not met, not promoted** - test Brier not lower than frequency baseline; test log loss not lower than frequency baseline; Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **collective: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero
