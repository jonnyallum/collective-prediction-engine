# CPE-03b Validation-Only Calibration Protocol (exploratory)

Status: frozen before any CPE-03b run.

## Standing
- The EPL test split (2023/24 and 2024/25) was already scored in CPE-03 (`docs/CPE-03-PROTOCOL.md`). Any test result in CPE-03b is therefore **exploratory and non-confirmatory** (`exploratory_reused_test: true`).
- No model is promoted on the strength of CPE-03b. Promotion requires evaluation on a fresh holdout that has not been scored or inspected.

## Data, split and models
- Same pinned CSV, approved manifest, zero-exclusion gate and chronological split as CPE-03; any gate failure aborts with no score.
- `FrequencyBaseline(smoothing=1)`, `EloModel(1500, 65, 20, 0.28)` and `PoissonModel(smoothing=1, max_iter=200, tol=1e-9)` with `max_goals=10` are fit on train only and never refit.

## Calibration
- `ShrinkageCalibrator` blends `(1 - alpha) * p + alpha * base_rates` for Elo and Poisson separately.
- Base rates are the unsmoothed empirical 1X2 rates of the train split.
- Alpha grid: 0.00 to 0.50 in steps of 0.01 (51 values).
- Alpha minimises **validation** log loss; ties go to the smaller alpha. Test data is never passed to the calibrator, and a fitted calibrator is never refit.

## Metrics and criteria
- Report n, Brier, log loss, accuracy, top-label 10-bin reliability and ECE on validation and test, for raw and calibrated models.
- Thresholds are unchanged from CPE-03: lower test Brier and log loss than the frequency baseline, paired bootstrap 95% CI (2,000 resamples, seed 20270101) of the Brier difference above zero, test ECE <= 0.03 and no bin with n >= 30 and absolute gap > 0.10.
- Meeting the criteria is reported as "exploratory criteria met", never as acceptance.
