# CPE-02 Football 1X2 Pre-registration

Status: framework only. **No licensed real dataset has been loaded or verified yet; all tests are synthetic-only.** Nothing below has been evaluated on real matches.

## Target
- Market: match result 1X2 (`home`, `draw`, `away`), resolved on the **full-time (90 minutes plus stoppage)** score. Extra time and penalty shootouts are ignored.
- Forecast cutoff: predictions use only information available **before kickoff** (UTC). Final scores never feed a prediction for the same or any earlier fixture.

## Splits
- Chronological by kickoff only, with strict boundaries: `train < val_start <= validation < test_start <= test`. No shuffling, no k-fold.
- Train/validation/test are disjoint by `fixture_id`. Any train fixture at/after `val_start`, validation fixture at/after `test_start`, or test fixture before `test_start` is rejected (`SplitLeakageError`).
- Models are fit on train only. Validation is reserved for tuning hyperparameters (smoothing, Elo K, home advantage, draw_max) and is never scored as test. Test is used once per frozen configuration and is not refit or updated during evaluation.

## Exclusions
- Abandoned, postponed, or awarded/forfeited matches; fixtures without a confirmed full-time score.
- Duplicate fixtures, fixtures with a non-UTC or missing kickoff, and team-name conflicts unresolved at ingestion.
- Exclusions are decided from data quality flags before looking at any model score.

## Minimum samples
- At least 1,000 train fixtures and 300 test fixtures, and at least 30 per result class in test. Below this, results are reported as exploratory and no acceptance claim is made.

## Models and metrics
- Baselines: smoothed empirical 1X2 frequency; Elo with home advantage (expected score mapped to 1X2 by a documented symmetric draw rule). No Poisson or other models yet.
- Metrics on test: multiclass Brier (sum over classes), log loss (probabilities clipped at 1e-15), top-1 accuracy, 10-bin reliability on top-class confidence, expected calibration error (ECE), and n.

## Acceptance
- A candidate model is accepted only if, on test, it has lower Brier **and** lower log loss than the frequency baseline, with the paired bootstrap 95% interval of the Brier difference excluding zero.
- Calibration: ECE <= 0.03 and no populated reliability bin (n >= 30) deviating from its mean confidence by more than 0.10.
- Accuracy is reported but is not an acceptance criterion.
- Any change to these thresholds after seeing test results must be recorded as a deviation.
