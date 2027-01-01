# CPE-03i Fresh Fourth-League Holdout Replication Protocol (frozen)

Status: frozen 2027-01-01 before any model scoring on this dataset.

## Purpose
Fresh unseen fourth-league confirmation of the CPE-03h constrained Elo+Dixon-Coles ensemble with validation-only temperature+base-rate shrinkage calibration.

## Pinned dataset
- Source: `openfootball/football.json` pinned commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CC0 1.0 Universal.
- Scope: Italian Serie A, 11 complete seasons 2013/14 through 2023/24 (`it.1.json`, 380 matches/season) = **4,180 completed fixtures**. 2024/25 excluded because source was incomplete.
- CSV `data/raw/openfootball_seriea_2013_2024.csv` SHA-256 `d8d44768edde49a99216c8b1afa82199890d972c9b49f0e3be14c766d539320c`; approved manifest pins each source file hash; zero exclusions required; local Italian date/time converted via `Europe/Rome` to UTC.
- No Serie A model metrics inspected before this protocol; only row availability/counts checked.

## Frozen splits (UTC kickoff boundaries)
- Train `< 2020-07-01T00:00:00Z`: 2,562 fixtures (fixed date splits COVID-delayed 2019/20).
- Validation `[2020-07-01, 2023-07-01)`: 1,238 fixtures.
- Test `>= 2023-07-01`: 380 fixtures (2023/24 only; above minimum 300 and 30/class).
- No refit on validation/test; no changes after seeing test.

## Frozen pipeline (identical to CPE-03h)
- Frequency baseline `smoothing=1.0`, train only.
- Elo tuned on validation with `initial_rating=1500`, `home_advantage {50,65,80}`, `k_factor {10,20,30,40}`, `draw_base {0.20,0.24,0.28,0.32}`.
- Dixon-Coles tuned on validation with `rho {-0.12,-0.06,0,0.06}`, `half_life_days {None,1095}`, `smoothing {1,2,5}`, `max_iter=200`, `tol=1e-9`, `max_goals=10`.
- Ensemble weight `w in {0,0.25,0.5,0.75,1}` (DC weight), temperature `gamma {0.5,0.6,...,1.5}`, shrinkage `alpha {0,0.05,...,0.4}` toward train base rates; select `(w,gamma,alpha)` solely by validation log loss deterministic grid tie-break.
- Same metrics/thresholds: lower test Brier and log loss than frequency, 2,000 paired bootstrap Brier diff vs frequency (seed 20270101) CI lower>0, calibration pass ECE<=0.03 and no populated n>=30 bin gap>0.10.
- Confirmation requires all criteria on fresh Serie A test. Nothing promoted automatically; forecasts advisory only, no betting.
