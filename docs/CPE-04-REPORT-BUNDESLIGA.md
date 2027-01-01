# CPE-04 Collective Augmentation Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE stages, so nothing here is promoted. Promotion requires confirmation on a fresh, unseen fifth league not used in development; forecasts are advisory only.

## Protocol
- CPE-04 (exploratory), see `docs/CPE-04-PROTOCOL.md`
- Model: linear mixture or logarithmic pool of Elo, Dixon-Coles and form+Elo logistic, then temperature, then shrinkage to train base rates
- Grid: weights simplex step 0.25 plus equal, gamma 0.5..1.5 step 0.1, alpha 0..0.30 step 0.05
- Selection: validation log loss only, ties to earliest candidate in grid order; thresholds: ECE<=0.03 and no n>=30 bin gap>0.10; bootstrap 2000 resamples, seed 20270101
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`, rows 4590, exclusions 0
- Splits: train 3060, validation 918, test 612

## Selected parameters

- elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- dixon_coles: {'rho': -0.06, 'half_life_days': 1095, 'smoothing': 5.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- form_logistic: {'l2': 0.1, 'max_iter': 400, 'lr': 0.5}
- Aggregation family: log_pool
- Weights (elo, dixon_coles, form_logistic): [0.25, 0.0, 0.75]
- Gamma: 1.10; alpha: 0.00
- Collective validation log loss: 1.0344

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 918 | 0.6438 | 1.0656 | 0.4542 | 0.0018 |
| elo | 918 | 0.6270 | 1.0426 | 0.4793 | 0.0216 |
| dixon_coles | 918 | 0.6312 | 1.0491 | 0.4695 | 0.0227 |
| form_logistic | 918 | 0.6224 | 1.0357 | 0.4924 | 0.0260 |
| collective | 918 | 0.6214 | 1.0344 | 0.4913 | 0.0350 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6574 | 1.0842 | 0.4118 | 0.0407 |
| elo | 612 | 0.6558 | 1.0829 | 0.4330 | 0.0540 |
| dixon_coles | 612 | 0.6512 | 1.0757 | 0.4330 | 0.0453 |
| form_logistic | 612 | 0.6500 | 1.0733 | 0.4232 | 0.0553 |
| collective | 612 | 0.6523 | 1.0765 | 0.4183 | 0.0655 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 136 | 0.3678 | 0.3971 |
| 0.4-0.5 | 294 | 0.4481 | 0.4116 |
| 0.5-0.6 | 112 | 0.5373 | 0.4643 |
| 0.6-0.7 | 36 | 0.6511 | 0.4722 |
| 0.7-0.8 | 34 | 0.7256 | 0.6176 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 87 | 0.3828 | 0.3793 |
| 0.4-0.5 | 356 | 0.4452 | 0.4326 |
| 0.5-0.6 | 99 | 0.5341 | 0.3838 |
| 0.6-0.7 | 52 | 0.6705 | 0.5385 |
| 0.7-0.8 | 18 | 0.7313 | 0.6667 |

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 39 | 0.3862 | 0.4615 |
| 0.4-0.5 | 423 | 0.4486 | 0.3830 |
| 0.5-0.6 | 142 | 0.5426 | 0.5211 |
| 0.6-0.7 | 8 | 0.6110 | 0.6250 |

### collective

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 54 | 0.3898 | 0.3333 |
| 0.4-0.5 | 346 | 0.4520 | 0.3960 |
| 0.5-0.6 | 153 | 0.5303 | 0.4444 |
| 0.6-0.7 | 59 | 0.6364 | 0.5593 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00157 | [-0.01400, +0.01629] | fail |
| dixon_coles | +0.00613 | [-0.00903, +0.02105] | fail |
| form_logistic | +0.00736 | [-0.00224, +0.01639] | fail |
| collective | +0.00510 | [-0.00677, +0.01682] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **collective: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
