# CPE-03e Dixon-Coles Time-Decay Football Protocol (frozen)

Status: frozen 2027-01-01 before any CPE-03e scoring.

## Confirmatory status
- CPE-03e is exploratory on both pinned CC0 leagues because their test splits were observed in CPE-03/03b/03c/03d. Nothing is promoted from them. Confirmation requires a fresh third-league holdout not yet scored with the frozen pipeline.

## Frozen pipeline
- Frequency baseline: smoothing 1.0, fit train only.
- Dixon-Coles model: team attack/defence + home advantage fit on train only, weighted iterative updates; optional exponential kickoff-age decay with half-life in days relative to max training kickoff; Dixon-Coles low-score tau correction on 0-0/0-1/1-0/1-1 (negative adjusted cells rejected); unseen teams use average strength; max_goals=10; max_iter=200, tol=1e-9.
- Tuning grid on validation log loss only: rho in {-0.12,-0.06,0.0,0.06}; half_life_days in {None,1095}; smoothing in {1.0,2.0,5.0}. Deterministic grid order tie-break.
- Temperature calibration per selected model: p_i -> p_i**gamma/sum(p_j**gamma), gamma 0.50..1.50 step 0.05, selected by validation log loss only; ties smaller gamma.
- Test predicted once after tuning/calibration; no refit.
- Metrics/thresholds same as CPE-03: multiclass Brier, log loss, accuracy, top-label 10-bin reliability/ECE, 2000 paired bootstrap Brier diff vs frequency (seed 20270101, positive = model better), calibration pass ECE<=0.03 with no populated n>=30 bin gap>0.10.
- Exploratory success requires lower test Brier+log loss, bootstrap CI lower>0, calibration pass; still no promotion without fresh third-league confirmation.
