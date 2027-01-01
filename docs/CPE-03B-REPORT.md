# CPE-03b Calibrated Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the EPL test split was already scored in CPE-03, so nothing here is promoted. Promotion requires a fresh, unseen holdout.

## Protocol
- CPE-03b (exploratory), see `docs/CPE-03B-PROTOCOL.md`
- Alpha grid 0.00..0.50 step 0.01; selection: validation log loss, ties to smaller alpha
- Base rates: train empirical 1X2 rates; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`, rows 5700, exclusions 0
- Splits: train 3734, validation 1206, test 760

## Selected alpha

| Model | Alpha | Validation log loss |
|---|---|---|
| elo | 0.50 | 1.0505 |
| poisson | 0.14 | 1.0431 |

Base rates: home 0.4563, draw 0.2469, away 0.2967

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| elo | 1206 | 0.6478 | 1.0766 | 0.4718 | 0.0729 |
| poisson | 1206 | 0.6292 | 1.0439 | 0.4643 | 0.0321 |
| elo_calibrated | 1206 | 0.6335 | 1.0505 | 0.4585 | 0.0278 |
| poisson_calibrated | 1206 | 0.6286 | 1.0431 | 0.4643 | 0.0228 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| elo | 760 | 0.6408 | 1.0655 | 0.4750 | 0.0713 |
| poisson | 760 | 0.6215 | 1.0341 | 0.4842 | 0.0312 |
| elo_calibrated | 760 | 0.6300 | 1.0468 | 0.4579 | 0.0332 |
| poisson_calibrated | 760 | 0.6222 | 1.0352 | 0.4842 | 0.0328 |

## Calibrated test reliability (top-label, 10 bins)

### elo_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 60 | 0.3841 | 0.3000 |
| 0.4-0.5 | 454 | 0.4549 | 0.4405 |
| 0.5-0.6 | 200 | 0.5473 | 0.4900 |
| 0.6-0.7 | 44 | 0.6637 | 0.7045 |
| 0.7-0.8 | 2 | 0.7013 | 0.5000 |

### poisson_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 70 | 0.3884 | 0.3714 |
| 0.4-0.5 | 489 | 0.4579 | 0.4724 |
| 0.5-0.6 | 105 | 0.5289 | 0.4190 |
| 0.6-0.7 | 90 | 0.6465 | 0.7000 |
| 0.7-0.8 | 6 | 0.7134 | 0.6667 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00729 | [-0.01121, +0.02709] | fail |
| poisson | +0.02666 | [+0.01419, +0.03967] | fail |
| elo_calibrated | +0.01813 | [+0.00820, +0.02860] | fail |
| poisson_calibrated | +0.02591 | [+0.01500, +0.03722] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **poisson: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **elo_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **poisson_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
