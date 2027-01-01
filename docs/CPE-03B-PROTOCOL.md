# CPE-03b Validation-Only Calibration Protocol (exploratory)

Status: frozen before running any CPE-03b evaluation.

## Status of the evidence
- The EPL test split (kickoff >= 2023-07-01T00:00:00Z) was already scored in CPE-03 (`docs/CPE-03-PROTOCOL.md`).
- CPE-03b therefore reuses an observed test set. Its results are **exploratory and non-confirmatory** and are flagged `exploratory_reused_test: true`.
- No model is promoted on CPE-03b evidence. Promotion requires evaluation on a fresh, untouched holdout.

## Data and split
Identical to CPE-03: same pinned CSV, approved manifest, zero exclusions, and the same chronological train / validation / test boundaries.

## Models
- Raw models are unchanged from CPE-03 and fit on train only: `FrequencyBaseline(smoothing=1)`, `EloModel(1500, 65, 20, 0.28)`, `PoissonModel(smoothing=1, max_iter=200, tol=1e-9)` with `max_goals=10`.
- Calibrated models: `ShrinkageCalibrator` for Elo and Poisson, `p' = (1 - alpha) * p + alpha * base_rates`.
- `base_rates` are the unsmoothed empirical train 1X2 rates.

## Calibration rule
- Alpha grid: 0.00 to 0.50 inclusive, step 0.01 (51 values).
- Alpha is selected by minimum validation log loss of the blended probabilities; ties go to the smaller alpha.
- Calibrators see validation data only. Test data is never passed to a calibrator and no model is refit after train.

## Evaluation and thresholds (unchanged from CPE-03)
- Report n, Brier, log loss, accuracy, 10-bin top-label reliability and ECE for raw and calibrated models on validation and test.
- Calibrated challengers are compared with the frequency baseline on test with a paired bootstrap of the Brier difference (2,000 resamples, seed 20270101, 95% percentile CI).
- Calibration pass: test ECE <= 0.03 and no bin with n >= 30 having |accuracy - mean confidence| > 0.10.
- A calibrated challenger meets the criteria only with lower Brier, lower log loss, a CI entirely above zero, and calibration pass. Even then it is reported as exploratory and is not promoted.
