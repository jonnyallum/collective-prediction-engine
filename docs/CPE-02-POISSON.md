# CPE-02b Poisson Score Model

Status: **synthetic-only. No real dataset has been loaded or verified.** Tests in
`tests/test_poisson.py` use generated fixtures; no network or external data is used.
The model has not been evaluated against the `docs/CPE-02-PREREG.md` acceptance criteria.

## Assumptions
- Home and away goals are independent Poisson variables (no draw inflation or low-score correction).
- `home_mu = mu * home_advantage * attack[home] * defence[away]`; `away_mu = mu * attack[away] * defence[home]`.
- Strengths are static over the training window (no time decay). Regulation-time goals only.

## Fitting (`PoissonModel.fit`)
- Pure-Python multiplicative (coordinate-wise Poisson MLE) updates, at most `max_iter` sweeps, stopping when the largest parameter change is below `tol`.
- Each attack/defence value has a mean-1 prior worth `smoothing` pseudo-goals: `(goals + s) / (exposure + s)`, so sparse teams shrink toward average. `home_advantage` and `mu` use closed-form updates.
- Fixtures are sorted by `(kickoff, fixture_id)` and teams by name, so the result does not depend on input order.
- Unseen teams use attack = defence = 1. Expected goals are floored at `1e-3`, so they are always positive (e.g. all-0-0 data).

## Truncation and errors
- `score_matrix(home, away, max_goals=10)` returns raw probabilities for 0..`max_goals` goals per side. Mass above that is dropped, not renormalised (for means up to about 3 the lost tail is below 1e-4 at the default).
- `predict` and `simulate` renormalise over the truncated support, so `predict` sums to 1 and matches the matrix exactly.
- `FootballError` is raised for `n < 1`, `max_goals < 1`, non-int or negative `seed`, non-finite or negative `smoothing`, `tol <= 0`, `max_iter < 1`, empty training data, and use before `fit`.

## Monte Carlo (`PoissonModel.simulate`)
- Draws `n` scores by inverse CDF over the normalised matrix with `random.Random(seed)`; the same model, inputs and seed always give an identical `SimulationResult`.
- Reports empirical 1X2 probabilities, standard error `sqrt(p(1-p)/n)` per outcome, and score frequencies keyed by `(home_goals, away_goals)`.
- Pin the seed in any recorded experiment and store it with the result. The standard error covers sampling noise only, not model error.
