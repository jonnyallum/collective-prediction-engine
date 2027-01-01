# CPE-04c Fresh Sixth-League Holdout English Championship Replication Report

> Fresh unseen large holdout: protocol docs/CPE-04C-PROTOCOL.md was frozen before any Championship metrics were inspected. The collective model met all frozen criteria: Brier 0.6418 vs frequency 0.6466, log loss 1.0628 vs 1.0697, ECE 0.0272, bootstrap Brier diff +0.00478 CI [+0.00022,+0.00924]. CONFIRMED as evidence on this unseen league; not automatically deployed and forecasts remain advisory, no betting.

## Protocol
- CPE-04 (exploratory), see `docs/CPE-04-PROTOCOL.md`
- Model: linear mixture or logarithmic pool of Elo, Dixon-Coles and form+Elo logistic, then temperature, then shrinkage to train base rates
- Grid: weights simplex step 0.25 plus equal, gamma 0.5..1.5 step 0.1, alpha 0..0.30 step 0.05
- Selection: validation log loss only, ties to earliest candidate in grid order; thresholds: ECE<=0.03 and no n>=30 bin gap>0.10; bootstrap 2000 resamples, seed 20270101
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `0147ae45cd03939639b2319acd82bdc2563c14e0fb7a6cee948232f1c57322b7`, rows 7196, exclusions 0
- Splits: train 4416, validation 1666, test 1114

## Selected parameters

- elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- dixon_coles: {'rho': 0.0, 'half_life_days': 1095, 'smoothing': 2.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- form_logistic: {'l2': 0.1, 'max_iter': 400, 'lr': 0.5}
- Aggregation family: linear
- Weights (elo, dixon_coles, form_logistic): [0.25, 0.25, 0.5]
- Gamma: 1.00; alpha: 0.00
- Collective validation log loss: 1.0662

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1666 | 0.6542 | 1.0804 | 0.4220 | 0.0039 |
| elo | 1666 | 0.6446 | 1.0673 | 0.4376 | 0.0241 |
| dixon_coles | 1666 | 0.6454 | 1.0679 | 0.4382 | 0.0184 |
| form_logistic | 1666 | 0.6448 | 1.0671 | 0.4406 | 0.0100 |
| collective | 1666 | 0.6442 | 1.0662 | 0.4388 | 0.0136 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1114 | 0.6466 | 1.0697 | 0.4506 | 0.0247 |
| elo | 1114 | 0.6428 | 1.0645 | 0.4587 | 0.0239 |
| dixon_coles | 1114 | 0.6419 | 1.0632 | 0.4569 | 0.0252 |
| form_logistic | 1114 | 0.6426 | 1.0638 | 0.4569 | 0.0234 |
| collective | 1114 | 0.6418 | 1.0628 | 0.4578 | 0.0272 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 127 | 0.3739 | 0.4016 |
| 0.4-0.5 | 873 | 0.4375 | 0.4582 |
| 0.5-0.6 | 89 | 0.5422 | 0.5169 |
| 0.6-0.7 | 24 | 0.6476 | 0.5417 |
| 0.7-0.8 | 1 | 0.7094 | 1.0000 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 143 | 0.3883 | 0.3776 |
| 0.4-0.5 | 884 | 0.4391 | 0.4627 |
| 0.5-0.6 | 65 | 0.5404 | 0.4769 |
| 0.6-0.7 | 22 | 0.6058 | 0.6818 |

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 88 | 0.3806 | 0.3636 |
| 0.4-0.5 | 938 | 0.4338 | 0.4595 |
| 0.5-0.6 | 88 | 0.5289 | 0.5227 |

### collective

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 88 | 0.3857 | 0.3636 |
| 0.4-0.5 | 937 | 0.4346 | 0.4610 |
| 0.5-0.6 | 88 | 0.5473 | 0.5114 |
| 0.6-0.7 | 1 | 0.6061 | 1.0000 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00380 | [-0.00176, +0.00957] | pass |
| dixon_coles | +0.00469 | [-0.00041, +0.00991] | pass |
| form_logistic | +0.00402 | [-0.00026, +0.00812] | pass |
| collective | +0.00478 | [+0.00022, +0.00924] | pass |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Confirmation decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero
- **dixon_coles: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero
- **form_logistic: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero
- **collective: CONFIRMED on fresh holdout** - all frozen criteria met (lower Brier/log loss, bootstrap CI lower > 0, calibration pass); evidence supports the collective pipeline on this unseen league. No automatic deployment or betting.
