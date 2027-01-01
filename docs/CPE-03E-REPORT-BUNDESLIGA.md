# CPE-03e Dixon-Coles Time-Decay Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in CPE-03 to CPE-03d, so nothing here is promoted. Promotion requires a fresh third-league holdout not yet scored with the frozen pipeline.

## Protocol
- CPE-03e (exploratory), see `docs/CPE-03E-PROTOCOL.md`
- Grid: rho {-0.12,-0.06,0,0.06} x half_life_days {None,1095} x smoothing {1,2,5}
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`, rows 4590, exclusions 0
- Splits: train 3060, validation 918, test 612

## Selected parameters and gamma

- Parameters: rho=-0.06, half_life_days=1095, smoothing=5.0, max_iter=200, tol=1e-09, max_goals=10
- Tuning validation log loss: 1.0491
- Gamma: 0.90

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 918 | 0.6438 | 1.0656 | 0.4542 | 0.0018 |
| dixon_coles | 918 | 0.6312 | 1.0491 | 0.4695 | 0.0227 |
| dixon_coles_calibrated | 918 | 0.6308 | 1.0485 | 0.4695 | 0.0191 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6574 | 1.0842 | 0.4118 | 0.0407 |
| dixon_coles | 612 | 0.6512 | 1.0757 | 0.4330 | 0.0453 |
| dixon_coles_calibrated | 612 | 0.6488 | 1.0722 | 0.4330 | 0.0479 |

## Test reliability (top-label, 10 bins)

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 87 | 0.3828 | 0.3793 |
| 0.4-0.5 | 356 | 0.4452 | 0.4326 |
| 0.5-0.6 | 99 | 0.5341 | 0.3838 |
| 0.6-0.7 | 52 | 0.6705 | 0.5385 |
| 0.7-0.8 | 18 | 0.7313 | 0.6667 |

### dixon_coles_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 132 | 0.3848 | 0.4242 |
| 0.4-0.5 | 337 | 0.4424 | 0.4125 |
| 0.5-0.6 | 80 | 0.5286 | 0.4125 |
| 0.6-0.7 | 56 | 0.6547 | 0.5714 |
| 0.7-0.8 | 7 | 0.7181 | 0.7143 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| dixon_coles | +0.00613 | [-0.00903, +0.02105] | fail |
| dixon_coles_calibrated | +0.00860 | [-0.00534, +0.02200] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles_calibrated: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
