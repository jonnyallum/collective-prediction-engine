# CPE-03i Fresh Fourth-League Holdout Serie A Replication Report

> Fresh unseen fourth-league holdout: protocol docs/CPE-03I-PROTOCOL.md was frozen before any Serie A metrics were inspected. Pipeline did not confirm; nothing promoted.

## Protocol
- CPE-03h (exploratory), see `docs/CPE-03H-PROTOCOL.md`
- Model: (1-w)*Elo + w*Dixon-Coles, temperature then shrinkage to train base rates
- Grid: w {0,0.25,0.5,0.75,1}, gamma 0.5..1.5 step 0.1, alpha 0..0.4 step 0.05
- Selection: validation log loss only, ties to earliest grid point; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `d8d44768edde49a99216c8b1afa82199890d972c9b49f0e3be14c766d539320c`, rows 4180, exclusions 0
- Splits: train 2562, validation 1238, test 380

## Selected parameters

- Elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- Dixon-Coles: {'rho': -0.06, 'half_life_days': 1095, 'smoothing': 5.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- Ensemble weight w (Dixon-Coles share): 0.5
- Gamma: 0.90; alpha: 0.00
- Ensemble validation log loss: 1.0424

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1238 | 0.6563 | 1.0826 | 0.4111 | 0.0321 |
| elo | 1238 | 0.6283 | 1.0446 | 0.4693 | 0.0246 |
| dixon_coles | 1238 | 0.6284 | 1.0443 | 0.4669 | 0.0341 |
| ensemble | 1238 | 0.6270 | 1.0424 | 0.4661 | 0.0360 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 380 | 0.6589 | 1.0881 | 0.4184 | 0.0249 |
| elo | 380 | 0.6531 | 1.0802 | 0.4500 | 0.0547 |
| dixon_coles | 380 | 0.6515 | 1.0762 | 0.4342 | 0.0519 |
| ensemble | 380 | 0.6483 | 1.0722 | 0.4395 | 0.0405 |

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

### ensemble

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 83 | 0.3707 | 0.3976 |
| 0.4-0.5 | 190 | 0.4435 | 0.4316 |
| 0.5-0.6 | 68 | 0.5431 | 0.4412 |
| 0.6-0.7 | 32 | 0.6516 | 0.5938 |
| 0.7-0.8 | 7 | 0.7309 | 0.4286 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00572 | [-0.01472, +0.02755] | fail |
| dixon_coles | +0.00739 | [-0.01284, +0.02984] | fail |
| ensemble | +0.01051 | [-0.00764, +0.03028] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Confirmation decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **ensemble: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
