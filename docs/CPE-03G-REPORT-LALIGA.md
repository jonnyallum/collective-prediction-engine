# CPE-03g Form + Elo Logistic Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE protocols, so nothing here is promoted. Promotion requires a fresh, unseen fourth-league holdout scored only after this protocol and model are frozen.

## Protocol
- CPE-03g (exploratory), see `docs/CPE-03G-PROTOCOL.md`
- Model: Elo expected score + last-5 form, multinomial logistic, train-state frozen
- Grid: l2 {0.01,0.1,1.0}, max_iter 400, lr 0.5
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `2f5298f363b0f1e5836ac8c15ac493ec49e667eb08f97e4cf1de74fe50d13911`, rows 4940, exclusions 0
- Splits: train 2983, validation 1197, test 760

## Selected l2 and gamma

- l2: 0.1
- Tuning validation log loss: 1.0573
- Gamma: 0.80

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1197 | 0.6508 | 1.0757 | 0.4403 | 0.0296 |
| form_logistic | 1197 | 0.6372 | 1.0573 | 0.4603 | 0.0325 |
| form_logistic_calibrated | 1197 | 0.6356 | 1.0549 | 0.4603 | 0.0010 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6500 | 1.0747 | 0.4421 | 0.0278 |
| form_logistic | 760 | 0.6294 | 1.0469 | 0.4789 | 0.0301 |
| form_logistic_calibrated | 760 | 0.6287 | 1.0455 | 0.4789 | 0.0189 |

## Test reliability (top-label, 10 bins)

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 85 | 0.3752 | 0.3529 |
| 0.4-0.5 | 358 | 0.4499 | 0.4637 |
| 0.5-0.6 | 208 | 0.5482 | 0.4952 |
| 0.6-0.7 | 103 | 0.6379 | 0.6019 |
| 0.7-0.8 | 6 | 0.7198 | 0.5000 |

### form_logistic_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 185 | 0.3815 | 0.3838 |
| 0.4-0.5 | 347 | 0.4501 | 0.4726 |
| 0.5-0.6 | 189 | 0.5355 | 0.5291 |
| 0.6-0.7 | 39 | 0.6163 | 0.7436 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| form_logistic | +0.02063 | [+0.00796, +0.03299] | fail |
| form_logistic_calibrated | +0.02138 | [+0.01076, +0.03125] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **form_logistic: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
