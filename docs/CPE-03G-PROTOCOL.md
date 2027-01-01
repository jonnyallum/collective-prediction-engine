# CPE-03g Form + Elo Logistic Model Protocol (frozen)

Status: frozen 2027-01-01 before CPE-03g scoring.

## Scope
- Exploratory on already-observed EPL, Bundesliga and La Liga splits. Fresh confirmatory holdout must be an unseen fourth league scored only after this protocol and model are frozen.

## Frozen model/features
- Chronological train-state only; state frozen at end of train for validation/test predictions (no future outcomes, no refit).
- Pre-match features per fixture: Elo expected home score from ratings updated chronologically on train (initial 1500, home advantage 65, K 20), home/away last-5 average league points and average goal difference from train history; unseen teams default neutral.
- Standardize features using train mean/std; multinomial softmax logistic regression trained by deterministic full-batch gradient descent (max_iter 400, lr 0.5) with L2 penalty on weights only; l2 grid {0.01, 0.1, 1.0} selected by validation log loss (train-only fits). No test data in feature statistics, fitting, selection or calibration.
- Temperature calibration: p_i -> p_i**gamma/sum(p_j**gamma), gamma 0.50..1.50 step 0.05, selected by validation log loss only, ties smaller gamma.

## Metrics/decision
- Same as CPE-03: frequency baseline smoothing 1.0; multiclass Brier, log loss, accuracy, reliability/ECE; 2000 paired bootstrap Brier difference vs frequency (seed 20270101, positive = model better); calibration pass ECE<=0.03 and no populated n>=30 bin gap >0.10.
- Exploratory success requires lower test Brier and log loss, bootstrap CI lower>0, calibration pass. Nothing promoted without fresh fourth-league confirmation.
