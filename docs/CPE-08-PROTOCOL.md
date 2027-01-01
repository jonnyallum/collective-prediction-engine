# CPE-08 Market–Model Probability Pooling Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any horse-racing data or pooled score is evaluated. Research tooling only; no betting, wagering, broker access or automated execution.

## Scope
- Build Python stdlib-only pooling primitives for combining a model's multi-runner probability forecast with a same-cutoff de-vigged market probability baseline, plus chronological training-only selection of a single scalar market weight.
- This increment adds probability-combination math only. It does not acquire data, fit a fundamental model, inspect racing outcomes or authorise any wager.
- The purpose is to test the research finding that the market is the dominant forecaster: the model must prove incremental skill conditional on the same-cutoff market probabilities.

## Frozen rules
- `log_pool(model_probs, market_probs, market_weight)`:
  - Requires non-empty probability mappings over identical non-empty runner labels, each satisfying the CPE-06 simplex rules (finite non-negative, sum to 1 within 1e-9), and a finite non-bool `market_weight` `w` with `0 <= w <= 1`.
  - Computes runner log score `(1-w)*ln(p_model) + w*ln(p_market)` where any zero-probability component with a strictly positive exponent gives zero pooled probability for that runner; exponents of zero contribute no penalty. Normalises via max-shifted exponentiation (softmax) to sum to 1.
  - Endpoints: `w=0` returns the model probabilities and `w=1` returns the market probabilities. A pool with no positive mass raises `RacingError`.
- `fit_market_weight(model_forecasts, market_forecasts, results, grid=None)`:
  - Inputs are CPE-06 `RaceForecast` and `RaceResult` sequences. Model and market forecasts must match results one-to-one by `race_id`, with equal `off_time`, equal `cutoff` and equal `issued_at` (same information snapshot), and equal runner sets per race. Duplicate, missing or mismatched races raise `RacingError`.
  - `ABANDONED` races are excluded from fitting and counted. At least one scored race is required.
  - Default weight grid is `0.00, 0.05, ..., 1.00` (21 values); a custom grid must be a non-empty iterable of unique finite weights in `[0, 1]`.
  - For each candidate weight, compute mean race natural-log loss over all scored races using the pooled probabilities for the official winner. Choose the weight with the lowest mean log loss; on exact ties choose the larger market weight (more conservative, market-anchored). Return a dict with `market_weight`, `n`, `abandoned_count`, `mean_log_loss`.
  - Weight selection is training-only and chronological. The selected weight must be frozen before evaluation on any held-out/racing shadow window; never refit on the evaluation set. This function is not a licence to p-hack weights or thresholds.
- Advisory only: no bets, trades, account credentials, automatic promotion or operational use. A NO-GO or weight collapsing to 1.0 (market-only) is a valid successful result.
