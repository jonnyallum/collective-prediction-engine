# CPE-03g Form + Elo Logistic Football Evaluation (exploratory)

> Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in earlier CPE protocols, so nothing here is promoted. Promotion requires a fresh, unseen fourth-league holdout scored only after this protocol and model are frozen.

## Protocol
- CPE-03g (exploratory), see `docs/CPE-03G-PROTOCOL.md`
- Model: Elo expected score + last-5 form, multinomial logistic, train-state frozen
- Grid: l2 {0.01,0.1,1.0}, max_iter 400, lr 0.5
- Gamma grid: 0.50..1.50 step 0.05, ties to smaller gamma; selection: validation log loss only; thresholds: same as CPE-03
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`, rows 5700, exclusions 0
- Splits: train 3734, validation 1206, test 760

## Selected l2 and gamma

- l2: 0.1
- Tuning validation log loss: 1.0508
- Gamma: 0.90

## Validation metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| form_logistic | 1206 | 0.6338 | 1.0508 | 0.4701 | 0.0323 |
| form_logistic_calibrated | 1206 | 0.6330 | 1.0499 | 0.4701 | 0.0141 |

## Test metrics

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|
| frequency | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| form_logistic | 760 | 0.6294 | 1.0449 | 0.4763 | 0.0440 |
| form_logistic_calibrated | 760 | 0.6290 | 1.0445 | 0.4763 | 0.0331 |

## Test reliability (top-label, 10 bins)

### form_logistic

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 92 | 0.3768 | 0.4783 |
| 0.4-0.5 | 462 | 0.4636 | 0.4329 |
| 0.5-0.6 | 130 | 0.5522 | 0.5000 |
| 0.6-0.7 | 72 | 0.6531 | 0.6944 |
| 0.7-0.8 | 4 | 0.7111 | 0.7500 |

### form_logistic_calibrated

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 92 | 0.3726 | 0.4783 |
| 0.4-0.5 | 462 | 0.4501 | 0.4329 |
| 0.5-0.6 | 137 | 0.5326 | 0.5109 |
| 0.6-0.7 | 69 | 0.6301 | 0.6957 |

## Bootstrap vs frequency baseline (test, paired Brier difference)

| Model | Brier diff (baseline - model) | 95% CI | Calibration |
|---|---|---|---|
| form_logistic | +0.01873 | [+0.00792, +0.03041] | fail |
| form_logistic_calibrated | +0.01917 | [+0.00908, +0.02979] | fail |

2000 paired resamples, seed 20270101; positive difference means the model is better.

## Exploratory decisions
- **form_logistic: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
- **form_logistic_calibrated: criteria not met, not promoted** - calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)
