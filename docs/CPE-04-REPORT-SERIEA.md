# CPE-04 Collective Augmentation Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE stages, so nothing here is promoted. Promotion requires confirmation on a fresh, unseen fifth league not used in development; forecasts are advisory only.

## Protocol
- CPE-04 (exploratory), see `docs/CPE-04-PROTOCOL.md`
- Model: linear mixture or logarithmic pool of Elo, Dixon-Coles and form+Elo logistic, then temperature, then shrinkage to train base rates
- Grid: weights simplex step 0.25 plus equal, gamma 0.5..1.5 step 0.1, alpha 0..0.30 step 0.05
- Selection: validation log loss only, ties to earliest candidate in grid order; thresholds: ECE<=0.03 and no n>=30 bin gap>0.10; bootstrap 2000 resamples, seed 20270101
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `d8d44768edde49a99216c8b1afa82199890d972c9b49f0e3be14c766d539320c`, rows 4180, exclusions 0
- Splits: train 2562, validation 1238, test 380

## Selected parameters

- elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- dixon_coles: {'rho': -0.06, 'half_life_days': 1095, 'smoothing': 5.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- form_logistic: {'l2': 0.01, 'max_iter': 400, 'lr': 0.5}
- Aggregation family: log_pool
- Weights (elo, dixon_coles, form_logistic): [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
- Gamma: 0.90; alpha: 0.00
- Collective validation log loss: 1.0418

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1238 | 0.6563 | 1.0826 | 0.4111 | 0.0321 |
| elo | 1238 | 0.6283 | 1.0446 | 0.4693 | 0.0246 |
| dixon_coles | 1238 | 0.6284 | 1.0443 | 0.4669 | 0.0341 |
| form_logistic | 1238 | 0.6281 | 1.0451 | 0.4661 | 0.0248 |
| collective | 1238 | 0.6265 | 1.0418 | 0.4693 | 0.0121 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 380 | 0.6589 | 1.0881 | 0.4184 | 0.0249 |
| elo | 380 | 0.6531 | 1.0802 | 0.4500 | 0.0547 |
| dixon_coles | 380 | 0.6515 | 1.0762 | 0.4342 | 0.0519 |
| form_logistic | 380 | 0.6526 | 1.0779 | 0.4421 | 0.0544 |
| collective | 380 | 0.6481 | 1.0712 | 0.4421 | 0.0355 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 79 | 0.3701 | 0.4177 |
| 0.4-0.5 | 161 | 0.4432 | 0.4286 |
| 0.5-0.6 | 91 | 0.5477 | 0.4945 |
| 0.6-0.7 | 27 | 0.6564 | 0.4074 |
| 0.7-0.8 | 21 | 0.7285 | 0.6190 |
| 0.8-0.9 | 1 | 0.8084 | 0.0000 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 66 | 0.3857 | 0.3485 |
| 0.4-0.5 | 181 | 0.4408 | 0.4254 |
| 0.5-0.6 | 90 | 0.5508 | 0.4556 |
| 0.6-0.7 | 33 | 0.6717 | 0.5455 |
| 0.7-0.8 | 8 | 0.7358 | 0.7500 |
| 0.8-0.9 | 2 | 0.8196 | 0.0000 |

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 42 | 0.3782 | 0.3333 |
| 0.4-0.5 | 191 | 0.4437 | 0.4346 |
| 0.5-0.6 | 76 | 0.5424 | 0.4342 |
| 0.6-0.7 | 58 | 0.6421 | 0.5172 |
| 0.7-0.8 | 12 | 0.7320 | 0.6667 |
| 0.8-0.9 | 1 | 0.8010 | 0.0000 |

### collective

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 75 | 0.3728 | 0.3867 |
| 0.4-0.5 | 195 | 0.4436 | 0.4308 |
| 0.5-0.6 | 68 | 0.5460 | 0.4706 |
| 0.6-0.7 | 35 | 0.6479 | 0.5714 |
| 0.7-0.8 | 7 | 0.7321 | 0.4286 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00572 | [-0.01472, +0.02755] | fail |
| dixon_coles | +0.00739 | [-0.01284, +0.02984] | fail |
| form_logistic | +0.00621 | [-0.01647, +0.02889] | fail |
| collective | +0.01078 | [-0.00795, +0.03105] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **collective: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
