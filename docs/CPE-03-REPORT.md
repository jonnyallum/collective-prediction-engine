# CPE-03 Football Qualification Report

## Provenance
- Source: OpenFootball English Premier League 2010/11-2024/25 (`openfootball-football-json-epl-2010-2025`), commit `968ca0175b30f684414ef1e71b8aafd840823fc4`
- Licence: CC0 1.0 Universal (public domain dedication)
- CSV SHA-256: `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`; rows 5700; exclusions 0
- Manifest digest: `4ed4abcd62b118aedfbb4631ce2a5ff378e9e08a92778152a6136007f2d4d04a`
- Provenance digest: `36a8a0c05a3c64dec8d6773b57f22d68f0eb540ca1e43ce099288bd5b5b84f6f`

## Splits
- Train: 3734 (before 2020-07-01T00:00:00.000000Z)
- Validation: 1206 (until 2023-07-01T00:00:00.000000Z)
- Test: 760

## Metrics

| Model | Split | n | Brier | Log loss | Accuracy | ECE |
|---|---|---|---|---|---|---|
| frequency | validation | 1206 | 0.6476 | 1.0694 | 0.4345 | 0.0218 |
| frequency | test | 760 | 0.6481 | 1.0703 | 0.4342 | 0.0220 |
| elo | validation | 1206 | 0.6478 | 1.0766 | 0.4718 | 0.0729 |
| elo | test | 760 | 0.6408 | 1.0655 | 0.4750 | 0.0713 |
| poisson | validation | 1206 | 0.6292 | 1.0439 | 0.4643 | 0.0321 |
| poisson | test | 760 | 0.6215 | 1.0341 | 0.4842 | 0.0312 |

## Test reliability (top-label, 10 bins)

### frequency

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.4-0.5 | 760 | 0.4562 | 0.4342 |

### elo

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 74 | 0.3796 | 0.3919 |
| 0.4-0.5 | 399 | 0.4736 | 0.4662 |
| 0.5-0.6 | 81 | 0.5557 | 0.3827 |
| 0.6-0.7 | 94 | 0.6430 | 0.4468 |
| 0.7-0.8 | 43 | 0.7358 | 0.6047 |
| 0.8-0.9 | 39 | 0.8227 | 0.6154 |
| 0.9-1.0 | 30 | 0.9056 | 0.7667 |

### poisson

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 70 | 0.3788 | 0.3714 |
| 0.4-0.5 | 432 | 0.4570 | 0.4699 |
| 0.5-0.6 | 156 | 0.5286 | 0.4423 |
| 0.6-0.7 | 89 | 0.6684 | 0.6966 |
| 0.7-0.8 | 13 | 0.7420 | 0.6154 |

## Challengers vs frequency baseline (test)

| Challenger | Lower Brier | Lower log loss | Brier diff (baseline - challenger) | 95% CI | Calibration | Accepted |
|---|---|---|---|---|---|---|
| elo | True | True | +0.00729 | [-0.01121, +0.02709] | fail | REJECTED |
| poisson | True | True | +0.02666 | [+0.01419, +0.03967] | fail | REJECTED |

Bootstrap: 2000 paired resamples over test fixtures, seed 20270101; positive difference means the challenger is better.

## Decisions
- **elo: REJECTED** - Brier-difference 95% CI does not exclude zero in the challenger's favour; calibration criterion failed (test ECE > 0.03 or a populated bin gap > 0.10)
- **poisson: REJECTED** - calibration criterion failed (test ECE > 0.03 or a populated bin gap > 0.10)
