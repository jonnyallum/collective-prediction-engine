# CPE-03h Constrained Ensemble + Shrinkage Calibration Protocol (frozen)

Status: frozen 2027-01-01 before CPE-03h scoring.

## Scope
- Development/explanatory evaluation on already-observed EPL, Bundesliga and La Liga splits.
- Fresh confirmatory holdout is reserved: an unseen fourth top league (Serie A 2013/14-2023/24) must be scored only after this protocol and code are frozen; no Serie A model metrics inspected beforehand.

## Frozen model family
- Frequency baseline: smoothing 1.0, train only.
- Elo and Dixon-Coles challengers: each tuned on validation only using the existing frozen grids in `docs/CPE-03C-PROTOCOL.md` and `docs/CPE-03E-PROTOCOL.md`; no test in tuning.
- Constrained probability ensemble: `p_blend = (1-w)*p_elo + w*p_dixon_coles`, weight `w in {0.0,0.25,0.50,0.75,1.0}`.
- Calibration on validation only: temperature `p_i -> p_i**gamma/sum(p_j**gamma)` with `gamma in {0.50,0.60,...,1.50}`, then linear shrinkage toward train empirical 1X2 base rates with `alpha in {0.0,0.05,...,0.40}`. Select `(w, gamma, alpha)` minimizing validation log loss, deterministic tie-break by grid order. No test data in weight/calibration selection.
- Test predicted once using frozen fitted models/tuned parameters/ensemble weights/calibration.

## Metrics and confirmation
- Same as CPE-03: multiclass Brier, log loss, accuracy, top-label 10-bin reliability/ECE; 2,000 paired bootstrap Brier difference vs frequency (seed 20270101, positive = model better); calibration pass ECE<=0.03 and no populated n>=30 bin gap>0.10.
- Exploratory success requires lower test Brier and log loss, bootstrap CI lower>0, calibration pass. Confirmation requires the same frozen pipeline/thresholds on the fresh Serie A holdout; nothing promoted without it. Forecasts advisory only, no betting.
