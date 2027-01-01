# CPE-03c Tuned + Temperature-Calibrated Football Evaluation Protocol (frozen)

Status: frozen 2027-01-01 before running CPE-03c on the real dataset.

## Scope and confirmatory status
- Dataset: pinned CC0 OpenFootball EPL 2010/11-2024/25 CSV and approved manifest (`docs/CPE-03-PROTOCOL.md`), zero exclusions required.
- The EPL test split (`kickoff >= 2023-07-01T00:00:00Z`) was already observed in CPE-03 and CPE-03b. CPE-03c is therefore **exploratory and non-confirmatory**. No challenger is promoted from it; promotion requires the same frozen pipeline on a fresh unseen league/holdout.

## Frozen splits
Same as CPE-03: train `< 2020-07-01T00:00:00Z`; validation `[2020-07-01, 2023-07-01)`; test `>= 2023-07-01`. Tuning and calibration use training/validation only; test is predicted once after tuning/calibration are frozen.

## Validation-only tuning grids
- Frequency baseline remains frozen at `smoothing=1.0`.
- Elo grid: `initial_rating=1500.0`, `home_advantage in {50,65,80}`, `k_factor in {10,20,30,40}`, `draw_base in {0.20,0.24,0.28,0.32}`. Each candidate fits on train only; select minimum validation log loss (deterministic tie-break by grid order).
- Poisson grid: `smoothing in {0.5,1.0,2.0,5.0,10.0}`, `max_iter=200`, `tol=1e-9`, `max_goals=10`. Each candidate fits on train only; select minimum validation log loss.
- Temperature calibration (one per selected challenger): `p_i -> p_i**gamma / sum(p_j**gamma)`, `gamma in {0.50,0.55,...,1.50}`; select gamma minimizing validation log loss; ties -> smaller gamma. No test data may enter tuning or calibration.

## Metrics and decisions
- Report n, multiclass Brier, log loss, accuracy, top-label 10-bin reliability and ECE on validation and test for tuned and temperature-calibrated models.
- Compare each model against frequency baseline on test with the same 2,000 paired bootstrap Brier difference (seed 20270101, positive = model better).
- Same calibration pass rule: test ECE <= 0.03 and no populated bin (n >= 30) with |accuracy - mean_confidence| > 0.10.
- Exploratory acceptance requires lower test Brier and lower test log loss than frequency, bootstrap CI lower bound > 0, and calibration pass. Even if met, result is exploratory only pending fresh unseen holdout.
