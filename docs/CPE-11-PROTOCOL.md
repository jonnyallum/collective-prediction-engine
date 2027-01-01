# CPE-11 Probability of Backtest Overfitting (CSCV) Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any real return matrix is evaluated. Research tooling only; no trading, orders, broker credentials, market data acquisition or investment advice.

## Scope
- Build a Python stdlib-only Probability of Backtest Overfitting (PBO) calculation using Combinatorially Symmetric Cross-Validation (CSCV) for a matrix of trial periodic returns.
- This increment adds multiple-testing statistics only. It does not acquire data, implement strategies, fit models, run live backtests, connect a broker or place orders.
- PBO complements the trial ledger/Deflated Sharpe work: it estimates how often the in-sample best trial underperforms the median trial out of sample when every tried variant is included.

## Frozen rules
- Input `returns_by_trial`: sequence of `N >= 2` trial return series; every series is a sequence of the same length `T >= 4` with finite non-bool real simple periodic returns strictly greater than -1. Reject strings/bytes, jagged lengths, non-finite values and too-short series. Order of trials is frozen (trial index 0..N-1) and must be supplied with the full trial list, never a selected subset.
- `n_blocks = S`: even integer with `4 <= S <= 16` and `T % S == 0`. The T observations are partitioned into S contiguous equal-sized chronological blocks. Each CSCV split chooses exactly `S/2` blocks as in-sample; the remaining `S/2` blocks are out-of-sample. All `C(S, S/2)` combinations are enumerated deterministically in `itertools.combinations(range(S), S/2)` order.
- Block score for a trial is the arithmetic mean of its periodic returns in the selected blocks (not annualised, no risk-free adjustment). For a split:
  1. Compute each trial's in-sample score (mean over its selected blocks) and out-of-sample score (mean over the complement blocks).
  2. Select the in-sample best trial: highest IS score; exact ties are broken by the lowest trial index (deterministic, no random jitter).
  3. Rank the selected trial's OOS score among all N trials in ascending order (rank 1 = worst) using average ranks for ties: `rank = 1 + count(oos_j < oos_selected) + 0.5 * count(j != selected and oos_j == oos_selected)`.
  4. Relative rank `omega = rank / (N + 1)`; logit `lambda = ln(omega / (1 - omega))`.
- `pbo` is the fraction of all combinations whose logit is `<= 0` (selected IS-best trial is at or below the OOS median). Return a dict with exactly: `pbo`, `n_trials`, `n_observations`, `n_blocks`, `n_combinations`, `logit_min`, `logit_max`, `logit_mean`. Empty/invalid inputs raise `OverfittingError`.
- PBO is a screening statistic, not proof of overfitting or edge, not a live-return forecast and not authorisation to trade. It depends on the trial list, block count and period; report them with every result. Poor or discarded trials must never be omitted. No automatic model/weight promotion, deployment or brokerage follows from any result.
