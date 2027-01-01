# CPE-03d Fresh-Holdout Bundesliga Replication Report

> Fresh unseen holdout: protocol docs/CPE-03D-PROTOCOL.md was frozen before any Bundesliga metrics were inspected. No challenger confirmed the pipeline; nothing promoted.

## Protocol
- CPE-03c (exploratory), see `docs/CPE-03C-PROTOCOL.md`
- Elo grid: home_advantage {50,65,80} x k_factor {10,20,30,40} x draw_base {0.20,0.24,0.28,0.32}
- Poisson grid: smoothing {0.5,1,2,5,10}
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`, rows 4590, exclusions 0
- Splits: train 3060, validation 918, test 612

## Selected parameters and gamma

| Model | Parameters | Tuning validation log loss | Gamma | Calibrated validation log loss |
|---|---|---|---|---|
| elo | initial_rating=1500.0, home_advantage=50.0, k_factor=10.0, draw_base=0.32 | 1.0426 | 0.95 | 1.0424 |
| poisson | smoothing=10.0, max_iter=200, tol=1e-09, max_goals=10 | 1.0539 | 0.85 | 1.0519 |

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 918 | 0.6438 | 1.0656 | 0.4542 | 0.0018 |
| elo | 918 | 0.6270 | 1.0426 | 0.4793 | 0.0216 |
| poisson | 918 | 0.6346 | 1.0539 | 0.4630 | 0.0307 |
| elo_calibrated | 918 | 0.6268 | 1.0424 | 0.4793 | 0.0279 |
| poisson_calibrated | 918 | 0.6333 | 1.0519 | 0.4630 | 0.0147 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6574 | 1.0842 | 0.4118 | 0.0407 |
| elo | 612 | 0.6558 | 1.0829 | 0.4330 | 0.0540 |
| poisson | 612 | 0.6503 | 1.0737 | 0.4346 | 0.0642 |
| elo_calibrated | 612 | 0.6543 | 1.0808 | 0.4330 | 0.0471 |
| poisson_calibrated | 612 | 0.6465 | 1.0686 | 0.4346 | 0.0370 |

## Calibrated test reliability (top-label, 10 bins)

### elo_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 139 | 0.3667 | 0.3957 |
| 0.4-0.5 | 297 | 0.4436 | 0.4141 |
| 0.5-0.6 | 108 | 0.5299 | 0.4537 |
| 0.6-0.7 | 54 | 0.6595 | 0.5370 |
| 0.7-0.8 | 14 | 0.7285 | 0.6429 |

### poisson_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 78 | 0.3892 | 0.3974 |
| 0.4-0.5 | 416 | 0.4423 | 0.4135 |
| 0.5-0.6 | 55 | 0.5284 | 0.4727 |
| 0.6-0.7 | 58 | 0.6463 | 0.5517 |
| 0.7-0.8 | 5 | 0.7111 | 1.0000 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| elo | +0.00157 | [-0.01400, +0.01629] | fail |
| poisson | +0.00701 | [-0.00783, +0.02163] | fail |
| elo_calibrated | +0.00307 | [-0.01172, +0.01688] | fail |
| poisson_calibrated | +0.01083 | [-0.00210, +0.02340] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Confirmation decisions
- **elo: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **poisson: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **elo_calibrated: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **poisson_calibrated: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
