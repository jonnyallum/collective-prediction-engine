# CPE-02 Football 1X2 Pre-registration

Status: framework only. **No licensed real dataset has been loaded or verified yet.**
All tests in `tests/test_football.py` use synthetic fixtures only. No network or external data is used.

## Target
- Market: full-time 1X2 (`home` / `draw` / `away`) from regulation-time goals. Extra time and penalty shootouts are ignored.
- Forecast cutoff: predictions use only information available strictly before kickoff (UTC). Results of the fixture itself, or of any fixture kicking off at or after it, are never used.

## Splits
- Chronological only, by UTC kickoff: train `< validation_start <=` validation `< test_start <=` test.
- Boundaries are fixed before any model is evaluated. No shuffling, no k-fold.
- Models are fit on train only. Validation is reserved for tuning; test is touched once for the reported result.
- Any train fixture at/after `validation_start`, validation fixture at/after `test_start`, test fixture before `test_start`, or repeated `fixture_id` is rejected as leakage.

## Exclusions
- Fixtures without a final full-time score, abandoned, postponed or awarded matches.
- Fixtures with naive/non-UTC kickoff times or negative/non-integer goals.
- Duplicate fixture ids.

## Minimum samples
- Train: at least 500 fixtures; test: at least 300 fixtures. Below this, results are reported as exploratory and not accepted.

## Baselines
- `FrequencyBaseline`: empirical 1X2 rates from train, additive smoothing (default 1).
- `EloModel`: chronological updates, initial rating 1500, home advantage 65, K=20; expected score mapped to 1X2 with a documented draw rule (see `cpe/football.py`).

## Acceptance (test split)
- Brier (multiclass, mean over fixtures) and log loss of any proposed model must be lower than `FrequencyBaseline` and not worse than `EloModel`.
- Calibration: expected calibration error (10 equal-width top-label bins) at most 0.05, with reliability bins reported.
- Accuracy is reported, not used for acceptance.
- A model failing any criterion is reported as failing; thresholds are not changed after seeing test results.
