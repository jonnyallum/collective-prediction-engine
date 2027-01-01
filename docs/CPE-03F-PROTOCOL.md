# CPE-03f Fresh Third-League Holdout Replication Protocol (frozen)

Status: frozen 2027-01-01 before any model scoring on this dataset.

## Purpose
Confirm or reject the frozen CPE-03e Dixon-Coles time-decay pipeline on a third top league never scored before: Spanish La Liga 2012/13-2024/25.

## Pinned dataset
- Source: `openfootball/football.json` commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CC0 1.0 Universal.
- Scope: 13 complete La Liga seasons (`es.1.json`, 380 matches per season) = **4,940 completed fixtures**.
- CSV: `data/raw/openfootball_laliga_2012_2025.csv`, SHA-256 `2f5298f363b0f1e5836ac8c15ac493ec49e667eb08f97e4cf1de74fe50d13911`.
- Approved manifest pins each source `es.1.json` SHA-256 and requires zero exclusions; local Spain date/time converted via `Europe/Madrid` to UTC.
- No La Liga model metrics inspected before this protocol; only row availability/counts checked.

## Frozen splits
- Train: `kickoff < 2020-07-01T00:00:00Z` — seasons 2012/13 through 2019/20, expected 3,040.
- Validation: `[2020-07-01, 2023-07-01)` — seasons 2020/21 through 2022/23, expected 1,140.
- Test: `>= 2023-07-01` — seasons 2023/24 and 2024/25, expected 760.

## Frozen pipeline (identical to CPE-03e)
- Frequency baseline `smoothing=1.0`, train only.
- Dixon-Coles low-score tau model with team attack/defence + home advantage and optional kickoff-age decay; grid `rho in {-0.12,-0.06,0.0,0.06}`, `half_life_days in {None,1095}`, `smoothing in {1.0,2.0,5.0}`, `max_iter=200`, `tol=1e-9`, `max_goals=10`. Each candidate train-only; select min validation log loss.
- Temperature calibration: gamma 0.50..1.50 step 0.05, selected on validation log loss only; ties smaller gamma.
- Same metrics and thresholds: lower test Brier and log loss than frequency, 2,000 paired bootstrap Brier difference CI lower bound > 0 (seed 20270101), calibration pass ECE<=0.03 with no populated n>=30 bin gap >0.10.
- Confirmation requires all criteria on this fresh test. Failure is reported honestly; forecasts remain advisory, no betting or operational promotion.
