# CPE-03g Form + Elo Logistic Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE protocols, so nothing here is promoted. Promotion requires a fresh, unseen fourth-league holdout scored only after this protocol and model are frozen.

## Protocol
- CPE-03g (exploratory), see `docs/CPE-03G-PROTOCOL.md`
- Model: Elo expected score + last-5 form, multinomial logistic, train-state frozen
- Grid: l2 {0.01,0.1,1.0}, max_iter 400, lr 0.5
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`, rows 4590, exclusions 0
- Splits: train 3060, validation 918, test 612

## Selected l2 and gamma

- l2: 0.1
- Tuning validation log loss: 1.0357
- Gamma: 1.15

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 918 | 0.6438 | 1.0656 | 0.4542 | 0.0018 |
| form_logistic | 918 | 0.6224 | 1.0357 | 0.4924 | 0.0260 |
| form_logistic_calibrated | 918 | 0.6218 | 1.0348 | 0.4924 | 0.0311 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 612 | 0.6574 | 1.0842 | 0.4118 | 0.0407 |
| form_logistic | 612 | 0.6500 | 1.0733 | 0.4232 | 0.0553 |
| form_logistic_calibrated | 612 | 0.6535 | 1.0778 | 0.4232 | 0.0742 |

## Test reliability (top-label, 10 bins)

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 39 | 0.3862 | 0.4615 |
| 0.4-0.5 | 423 | 0.4486 | 0.3830 |
| 0.5-0.6 | 142 | 0.5426 | 0.5211 |
| 0.6-0.7 | 8 | 0.6110 | 0.6250 |

### form_logistic_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 27 | 0.3887 | 0.4815 |
| 0.4-0.5 | 339 | 0.4516 | 0.3982 |
| 0.5-0.6 | 196 | 0.5348 | 0.4286 |
| 0.6-0.7 | 50 | 0.6198 | 0.5400 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| form_logistic | +0.00736 | [-0.00224, +0.01639] | fail |
| form_logistic_calibrated | +0.00386 | [-0.00719, +0.01460] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **form_logistic: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic_calibrated: criteria not met, not promoted** - Brier-difference 95% CI does not lie above zero; calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
