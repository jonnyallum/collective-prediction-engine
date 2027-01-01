# CPE-04b Fresh Fifth-League Holdout Replication Protocol (frozen)

Status: frozen 2027-01-01 before any model scoring on this dataset.

## Purpose
Fresh unseen fifth-league confirmation of the CPE-04 collective augmentation pipeline.

## Pinned dataset
- Source: `openfootball/football.json` pinned commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CC0 1.0 Universal.
- Scope: French Ligue 1, 10 complete source seasons 2014/15 through 2024/25; **2019/20 excluded before build because source was incomplete (279/380 scores)**; 2023/24 and 2024/25 have 306 matches (18-team format); other seasons 380. Total **3,652 completed fixtures**.
- CSV `data/raw/openfootball_ligue1_2014_2025.csv` SHA-256 `4875f8db01b35b837893e862d872d44b4d987fcf5e0c113822be10f76eab9462`; approved manifest pins source files; zero row exclusions; Europe/Paris -> UTC.
- No Ligue 1 model metrics inspected before freezing; only counts checked.

## Frozen splits (UTC)
- Train `< 2020-07-01T00:00:00Z`: 1,900 fixtures (2014/15-2018/19).
- Validation `[2020-07-01, 2023-07-01)`: 1,140 fixtures (2020/21-2022/23).
- Test `>= 2023-07-01`: 612 fixtures (2023/24-2024/25).
- No refit on validation/test.

## Frozen pipeline (identical to CPE-04)
- Frequency baseline smoothing 1.0, train only.
- Elo, Dixon-Coles, Form logistic each tuned on validation only using existing frozen grids from CPE-03C/E/G.
- Collective candidates: linear mixture or logarithmic opinion pool over three specialists; simplex weights step 0.25 plus equal; temperature gamma {0.5,0.6,...,1.5}; shrinkage alpha {0,0.05,...,0.30} toward train base rates; select family/weights/gamma/alpha solely by validation log loss deterministic tie-break.
- Same metrics/thresholds: lower test Brier and log loss than frequency, 2,000 paired bootstrap Brier diff vs frequency (seed 20270101) CI lower>0, calibration pass ECE<=0.03 and no populated n>=30 bin gap>0.10.
- Confirmation requires all criteria on fresh Ligue 1 test; nothing promoted automatically; forecasts advisory only, no betting.
