# CPE-04c Fresh Sixth-League Large-Holdout Replication Protocol (frozen)

Status: frozen 2027-01-01 before any model scoring on this dataset.

## Purpose
Fresh unseen large-league holdout confirmation/rejection of the frozen CPE-04 collective augmentation pipeline, with greater test power.

## Pinned dataset
- Source: `openfootball/football.json` pinned commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CC0 1.0 Universal.
- Scope: English Championship available seasons 2010/11-2015/16 and 2018/19-2024/25 (2016/17 and 2017/18 absent from source; excluded before build); 13 seasons, **7,196 completed fixtures**; 552 matches/season 2010/11-2020/21 and 557 matches/season 2021/22-2024/25.
- CSV `data/raw/openfootball_championship_2010_2025.csv` SHA-256 `0147ae45cd03939639b2319acd82bdc2563c14e0fb7a6cee948232f1c57322b7`; approved manifest pins source file hashes; zero row exclusions; Europe/London -> UTC.
- No Championship model metrics inspected before freezing; only row availability/counts checked.

## Frozen splits (UTC)
- Train `< 2020-07-01T00:00:00Z`: 4,416 fixtures.
- Validation `[2020-07-01, 2023-07-01)`: 1,666 fixtures.
- Test `>= 2023-07-01`: 1,114 fixtures (2023/24 and 2024/25).
- No refit on validation/test.

## Frozen pipeline (identical to CPE-04)
- Frequency baseline smoothing 1.0, train only.
- Elo, Dixon-Coles and form logistic each tuned on validation only using frozen grids from CPE-03C/E/G; all fit train only.
- Collective candidates: linear mixture or logarithmic opinion pool; simplex weights step 0.25 plus equal; temperature gamma {0.5,0.6,...,1.5}; shrinkage alpha {0,0.05,...,0.30} toward train base rates; select family/weights/gamma/alpha solely by validation log loss deterministic tie-break.
- Same metrics/thresholds: lower test Brier and log loss than frequency, 2,000 paired bootstrap Brier diff vs frequency (seed 20270101) CI lower>0, calibration pass ECE<=0.03 and no populated n>=30 bin gap>0.10.
- Confirmation requires all criteria on fresh Championship test. Nothing promoted automatically; forecasts advisory only, no betting or operational use.
