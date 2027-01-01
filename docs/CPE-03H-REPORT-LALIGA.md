# CPE-03h Elo + Dixon-Coles Ensemble Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE stages, so nothing here is promoted. Promotion requires the frozen fresh Serie A holdout scored with this unchanged pipeline.

## Protocol
- CPE-03h (exploratory), see `docs/CPE-03H-PROTOCOL.md`
- Model: (1-w)*Elo + w*Dixon-Coles, temperature then shrinkage to train base rates
- Grid: w {0,0.25,0.5,0.75,1}, gamma 0.5..1.5 step 0.1, alpha 0..0.4 step 0.05
- Selection: validation log loss only, ties to earliest grid point; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `2f5298f363b0f1e5836ac8c15ac493ec49e667eb08f97e4cf1de74fe50d13911`, rows 4940, exclusions 0
- Splits: train 2983, validation 1197, test 760

## Selected parameters

- Elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- Dixon-Coles: {'rho': -0.06, 'half_life_days': None, 'smoothing': 1.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- Ensemble weight w (Dixon-Coles share): 1.0
- Gamma: 0.80; alpha: 0.15
- Ensemble validation log loss: 1.0422

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1197 | 0.6508 | 1.0757 | 0.4403 | 0.0296 |
| elo | 1197 | 0.6350 | 1.0552 | 0.4444 | 0.0490 |
| dixon_coles | 1197 | 0.6299 | 1.0511 | 0.4637 | 0.0471 |
| ensemble | 1197 | 0.6263 | 1.0422 | 0.4695 | 0.0314 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6500 | 1.0747 | 0.4421 | 0.0278 |
| elo | 760 | 0.6299 | 1.0477 | 0.4645 | 0.0350 |
| dixon_coles | 760 | 0.6227 | 1.0392 | 0.4934 | 0.0440 |
| ensemble | 760 | 0.6210 | 1.0346 | 0.4921 | 0.0280 |

## Test reliability (top-label, 10 bins)

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 176 | 0.3644 | 0.3693 |
| 0.4-0.5 | 256 | 0.4418 | 0.4141 |
| 0.5-0.6 | 190 | 0.5453 | 0.5053 |
| 0.6-0.7 | 84 | 0.6475 | 0.5476 |
| 0.7-0.8 | 24 | 0.7434 | 0.7083 |
| 0.8-0.9 | 30 | 0.8275 | 0.7667 |

### dixon_coles

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 182 | 0.3775 | 0.4396 |
| 0.4-0.5 | 285 | 0.4635 | 0.4456 |
| 0.5-0.6 | 164 | 0.5619 | 0.5366 |
| 0.6-0.7 | 77 | 0.6482 | 0.5584 |
| 0.7-0.8 | 21 | 0.7628 | 0.6190 |
| 0.8-0.9 | 23 | 0.8531 | 0.7826 |
| 0.9-1.0 | 8 | 0.9229 | 0.7500 |

### ensemble

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 193 | 0.3746 | 0.4352 |
| 0.4-0.5 | 322 | 0.4459 | 0.4689 |
| 0.5-0.6 | 185 | 0.5335 | 0.5243 |
| 0.6-0.7 | 30 | 0.6369 | 0.6333 |
| 0.7-0.8 | 23 | 0.7405 | 0.7391 |
| 0.8-0.9 | 7 | 0.8081 | 0.8571 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.02017 | [+0.00271, +0.03767] | fail |
| dixon_coles | +0.02733 | [+0.01097, +0.04355] | fail |
| ensemble | +0.02900 | [+0.01685, +0.04125] | pass |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **elo: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **ensemble: criteria met, not promoted** - all exploratory criteria met (not a confirmation)
