# CPE-03e Dixon-Coles Time-Decay Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in CPE-03 to CPE-03d, so nothing here is promoted. Promotion requires a fresh third-league holdout not yet scored with the frozen pipeline.

## Protocol
- CPE-03e (exploratory), see `docs/CPE-03E-PROTOCOL.md`
- Grid: rho {-0.12,-0.06,0,0.06} x half_life_days {None,1095} x smoothing {1,2,5}
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`, rows 5700, exclusions 0
- Splits: train 3734, validation 1206, test 760

## Selected parameters and gamma

- Parameters: rho=0.06, half_life_days=None, smoothing=1.0, max_iter=200, tol=1e-09, max_goals=10
- Tuning validation log loss: 1.0429
- Gamma: 0.85

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| dixon_coles | 1206 | 0.6288 | 1.0429 | 0.4635 | 0.0389 |
| dixon_coles_calibrated | 1206 | 0.6273 | 1.0412 | 0.4635 | 0.0283 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| dixon_coles | 760 | 0.6214 | 1.0338 | 0.4842 | 0.0323 |
| dixon_coles_calibrated | 760 | 0.6211 | 1.0335 | 0.4842 | 0.0247 |

## Test reliability (top-label, 10 bins)

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 67 | 0.3854 | 0.3582 |
| 0.4-0.5 | 419 | 0.4621 | 0.4702 |
| 0.5-0.6 | 170 | 0.5315 | 0.4471 |
| 0.6-0.7 | 90 | 0.6718 | 0.7000 |
| 0.7-0.8 | 14 | 0.7431 | 0.5714 |

### dixon_coles_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 71 | 0.3789 | 0.3803 |
| 0.4-0.5 | 514 | 0.4515 | 0.4650 |
| 0.5-0.6 | 80 | 0.5244 | 0.4500 |
| 0.6-0.7 | 89 | 0.6343 | 0.6966 |
| 0.7-0.8 | 6 | 0.7059 | 0.6667 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| dixon_coles | +0.02675 | [+0.01411, +0.04004] | fail |
| dixon_coles_calibrated | +0.02705 | [+0.01625, +0.03827] | pass |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **dixon_coles: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles_calibrated: criteria met, not promoted** - all exploratory criteria met (not a confirmation)
