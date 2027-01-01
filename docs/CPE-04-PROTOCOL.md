# CPE-04 Collective Augmentation Protocol (frozen)

Status: frozen 2027-01-01 before CPE-04 scoring.

## Purpose
First bounded collective-augmentation increment: combine independent tuned specialists (Elo, Dixon-Coles low-score goal model, and chronological form+Elo logistic model) via validation-selected aggregation and calibration, and quantify incremental value versus each specialist and the frequency baseline.

## Frozen pool and aggregation
- Frequency baseline smoothing 1.0, train only.
- Specialists tuned on validation only using the frozen grids in CPE-03C, CPE-03E and CPE-03G; all fitted on train only; no test data in fitting/tuning/selection.
- Candidate aggregation families:
  1. Linear probability mixture `p = sum_i w_i p_i` over specialists.
  2. Logarithmic opinion pool `p_k proportional to exp(sum_i w_i log p_i,k)` (probabilities clipped only at 1e-12 for log).
- Weight candidates on the 3-specialist simplex with step 0.25 plus equal weights `(1/3,1/3,1/3)`; deterministic grid order.
- For each aggregation family and weight vector, apply temperature `p_i -> p_i**gamma/sum(p_j**gamma)` with gamma {0.5,0.6,...,1.5}, then linear shrinkage toward train empirical base rates with alpha {0,0.05,...,0.30}. Select family/weights/gamma/alpha solely by validation log loss (deterministic tie-break by family order, weight grid order, gamma, alpha).
- Test predicted once after selection; no refit on validation/test.

## Metrics and confirmation
- Report validation/test Brier, log loss, accuracy, top-label 10-bin reliability/ECE for baseline, each specialist, and collective.
- Paired bootstrap Brier difference vs frequency (2,000 resamples, seed 20270101, positive = model better); calibration pass ECE<=0.03 and no populated n>=30 bin gap>0.10.
- Exploratory success requires lower test Brier and log loss, bootstrap CI lower>0, calibration pass. Any promotion requires confirmation on a fresh unseen fifth league not used in development; forecasts advisory only, no betting.
