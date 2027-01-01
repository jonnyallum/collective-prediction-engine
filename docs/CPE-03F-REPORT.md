# CPE-03f Fresh Third-League Holdout La Liga Replication Report

> Fresh unseen third-league holdout: protocol docs/CPE-03F-PROTOCOL.md was frozen before any La Liga metrics were inspected. Pipeline did not confirm; nothing promoted.

## Protocol
- CPE-03e (exploratory), see `docs/CPE-03E-PROTOCOL.md`
- Grid: rho {-0.12,-0.06,0,0.06} x half_life_days {None,1095} x smoothing {1,2,5}
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `2f5298f363b0f1e5836ac8c15ac493ec49e667eb08f97e4cf1de74fe50d13911`, rows 4940, exclusions 0
- Splits: train 2983, validation 1197, test 760

## Selected parameters and gamma

- Parameters: rho=-0.06, half_life_days=None, smoothing=1.0, max_iter=200, tol=1e-09, max_goals=10
- Tuning validation log loss: 1.0511
- Gamma: 0.70

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1197 | 0.6508 | 1.0757 | 0.4403 | 0.0296 |
| dixon_coles | 1197 | 0.6299 | 1.0511 | 0.4637 | 0.0471 |
| dixon_coles_calibrated | 1197 | 0.6268 | 1.0433 | 0.4637 | 0.0347 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6500 | 1.0747 | 0.4421 | 0.0278 |
| dixon_coles | 760 | 0.6227 | 1.0392 | 0.4934 | 0.0440 |
| dixon_coles_calibrated | 760 | 0.6212 | 1.0351 | 0.4934 | 0.0385 |

## Test reliability (top-label, 10 bins)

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

### dixon_coles_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 213 | 0.3686 | 0.4319 |
| 0.4-0.5 | 346 | 0.4402 | 0.4711 |
| 0.5-0.6 | 149 | 0.5341 | 0.5570 |
| 0.6-0.7 | 22 | 0.6522 | 0.6364 |
| 0.7-0.8 | 22 | 0.7414 | 0.7727 |
| 0.8-0.9 | 8 | 0.8258 | 0.7500 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| dixon_coles | +0.02733 | [+0.01097, +0.04355] | fail |
| dixon_coles_calibrated | +0.02879 | [+0.01544, +0.04157] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Confirmation decisions
- **dixon_coles: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **dixon_coles_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
