# CPE-03h Elo + Dixon-Coles Ensemble Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE stages, so nothing here is promoted. Promotion requires the frozen fresh Serie A holdout scored with this unchanged pipeline.

## Protocol
- CPE-03h (exploratory), see `docs/CPE-03H-PROTOCOL.md`
- Model: (1-w)*Elo + w*Dixon-Coles, temperature then shrinkage to train base rates
- Grid: w {0,0.25,0.5,0.75,1}, gamma 0.5..1.5 step 0.1, alpha 0..0.4 step 0.05
- Selection: validation log loss only, ties to earliest grid point; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`, rows 4590, exclusions 0
- Splits: train 3060, validation 918, test 612

## Selected parameters

- Elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- Dixon-Coles: {'rho': -0.06, 'half_life_days': 1095, 'smoothing': 5.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- Ensemble weight w (Dixon-Coles share): 0.0
- Gamma: 1.10; alpha: 0.20
- Ensemble validation log loss: 1.0414

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 918 | 0.6438 | 1.0656 | 0.4542 | 0.0018 |
| elo | 918 | 0.6270 | 1.0426 | 0.4793 | 0.0216 |
| dixon_coles | 918 | 0.6312 | 1.0491 | 0.4695 | 0.0227 |
| ensemble | 918 | 0.6261 | 1.0414 | 0.4782 | 0.0269 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6574 | 1.0842 | 0.4118 | 0.0407 |
| elo | 612 | 0.6558 | 1.0829 | 0.4330 | 0.0540 |
| dixon_coles | 612 | 0.6512 | 1.0757 | 0.4330 | 0.0453 |
| ensemble | 612 | 0.6540 | 1.0804 | 0.4199 | 0.0573 |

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

### ensemble

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 96 | 0.3733 | 0.3750 |
| 0.4-0.5 | 320 | 0.4477 | 0.4031 |
| 0.5-0.6 | 133 | 0.5294 | 0.4135 |
| 0.6-0.7 | 54 | 0.6609 | 0.5926 |
| 0.7-0.8 | 9 | 0.7239 | 0.5556 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00157 | [-0.01400, +0.01629] | fail |
| dixon_coles | +0.00613 | [-0.00903, +0.02105] | fail |
| ensemble | +0.00331 | [-0.01014, +0.01628] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **ensemble: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
