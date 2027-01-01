# CPE-03c Tuned + Calibrated Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the EPL test split was already scored in CPE-03 and CPE-03b, so nothing here is promoted. Promotion requires a fresh, unseen holdout.

## Protocol
- CPE-03c (exploratory), see `docs/CPE-03C-PROTOCOL.md`
- Elo grid: home_advantage {50,65,80} x k_factor {10,20,30,40} x draw_base {0.20,0.24,0.28,0.32}
- Poisson grid: smoothing {0.5,1,2,5,10}
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`, rows 5700, exclusions 0
- Splits: train 3734, validation 1206, test 760

## Selected parameters and gamma

| Model | Parameters | Tuning validation log loss | Gamma | Calibrated validation log loss |
|---|---|---|---|---|
| elo | initial_rating=1500.0, home_advantage=50.0, k_factor=10.0, draw_base=0.28 | 1.0556 | 0.70 | 1.0460 |
| poisson | smoothing=0.5, max_iter=200, tol=1e-09, max_goals=10 | 1.0410 | 0.90 | 1.0404 |

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| elo | 1206 | 0.6356 | 1.0556 | 0.4685 | 0.0511 |
| poisson | 1206 | 0.6272 | 1.0410 | 0.4693 | 0.0246 |
| elo_calibrated | 1206 | 0.6298 | 1.0460 | 0.4685 | 0.0383 |
| poisson_calibrated | 1206 | 0.6266 | 1.0404 | 0.4693 | 0.0105 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| elo | 760 | 0.6272 | 1.0438 | 0.4750 | 0.0493 |
| poisson | 760 | 0.6214 | 1.0341 | 0.4803 | 0.0413 |
| elo_calibrated | 760 | 0.6236 | 1.0378 | 0.4750 | 0.0189 |
| poisson_calibrated | 760 | 0.6215 | 1.0342 | 0.4803 | 0.0354 |

## Calibrated test reliability (top-label, 10 bins)

### elo_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 63 | 0.3607 | 0.3333 |
| 0.4-0.5 | 521 | 0.4268 | 0.4453 |
| 0.5-0.6 | 101 | 0.5569 | 0.5644 |
| 0.6-0.7 | 41 | 0.6279 | 0.6098 |
| 0.7-0.8 | 34 | 0.7195 | 0.7647 |

### poisson_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 97 | 0.3835 | 0.3299 |
| 0.4-0.5 | 487 | 0.4523 | 0.4702 |
| 0.5-0.6 | 81 | 0.5363 | 0.4691 |
| 0.6-0.7 | 85 | 0.6309 | 0.7059 |
| 0.7-0.8 | 10 | 0.7145 | 0.6000 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.02091 | [+0.00412, +0.03827] | fail |
| poisson | +0.02674 | [+0.01467, +0.03919] | fail |
| elo_calibrated | +0.02456 | [+0.01178, +0.03811] | pass |
| poisson_calibrated | +0.02666 | [+0.01559, +0.03799] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **poisson: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **elo_calibrated: criteria met, not promoted** - all exploratory criteria met (not a confirmation)
- **poisson_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
