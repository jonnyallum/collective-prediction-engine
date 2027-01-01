# CPE-03h Elo + Dixon-Coles Ensemble Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE stages, so nothing here is promoted. Promotion requires the frozen fresh Serie A holdout scored with this unchanged pipeline.

## Protocol
- CPE-03h (exploratory), see `docs/CPE-03H-PROTOCOL.md`
- Model: (1-w)*Elo + w*Dixon-Coles, temperature then shrinkage to train base rates
- Grid: w {0,0.25,0.5,0.75,1}, gamma 0.5..1.5 step 0.1, alpha 0..0.4 step 0.05
- Selection: validation log loss only, ties to earliest grid point; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`, rows 5700, exclusions 0
- Splits: train 3734, validation 1206, test 760

## Selected parameters

- Elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.28}
- Dixon-Coles: {'rho': 0.06, 'half_life_days': None, 'smoothing': 1.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- Ensemble weight w (Dixon-Coles share): 0.75
- Gamma: 0.80; alpha: 0.00
- Ensemble validation log loss: 1.0412

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| elo | 1206 | 0.6356 | 1.0556 | 0.4685 | 0.0511 |
| dixon_coles | 1206 | 0.6288 | 1.0429 | 0.4635 | 0.0389 |
| ensemble | 1206 | 0.6271 | 1.0412 | 0.4693 | 0.0156 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| elo | 760 | 0.6272 | 1.0438 | 0.4750 | 0.0493 |
| dixon_coles | 760 | 0.6214 | 1.0338 | 0.4842 | 0.0323 |
| ensemble | 760 | 0.6211 | 1.0337 | 0.4803 | 0.0244 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 62 | 0.3713 | 0.3387 |
| 0.4-0.5 | 426 | 0.4523 | 0.4601 |
| 0.5-0.6 | 97 | 0.5394 | 0.3711 |
| 0.6-0.7 | 72 | 0.6306 | 0.5417 |
| 0.7-0.8 | 67 | 0.7210 | 0.6269 |
| 0.8-0.9 | 36 | 0.8353 | 0.7500 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 67 | 0.3854 | 0.3582 |
| 0.4-0.5 | 419 | 0.4621 | 0.4702 |
| 0.5-0.6 | 170 | 0.5315 | 0.4471 |
| 0.6-0.7 | 90 | 0.6718 | 0.7000 |
| 0.7-0.8 | 14 | 0.7431 | 0.5714 |

### ensemble

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 100 | 0.3838 | 0.3300 |
| 0.4-0.5 | 484 | 0.4459 | 0.4607 |
| 0.5-0.6 | 108 | 0.5468 | 0.5741 |
| 0.6-0.7 | 64 | 0.6419 | 0.6875 |
| 0.7-0.8 | 4 | 0.7163 | 0.7500 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.02091 | [+0.00412, +0.03827] | fail |
| dixon_coles | +0.02675 | [+0.01411, +0.04004] | fail |
| ensemble | +0.02703 | [+0.01601, +0.03869] | pass |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **ensemble: criteria met, not promoted** - all exploratory criteria met (not a confirmation)
