# CPE-07 Trial Accounting and Deflated Sharpe Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any financial strategy trial ledger is populated or any strategy score is evaluated. Research tooling only; no trading, orders, broker credentials or investment advice.

## Scope
- Build Python stdlib-only multiple-testing and trial-accounting primitives for the financial/trading research phase of the Collective Prediction Engine: append-only trial records, a count-aware family ledger and the Deflated Sharpe Ratio (DSR).
- This increment adds statistics and accounting only. It does not acquire market data, implement a strategy, run a backtest, connect a broker or place orders.
- The purpose is to stop a solo builder fooling themselves with the best of many tried variants. Every hypothesis, parameter set, universe, cost assumption and prompt variant counts as a trial.

## Frozen rules
- A `TrialRecord` is immutable and requires: non-empty `trial_id`, `family`, `hypothesis`, `params_digest`; finite per-period (non-annualised) `sharpe`; integer `n_observations >= 2`; finite `skew` (default 0.0); finite `kurtosis` (Pearson, non-excess, default 3.0); the exact convention must be stored because DSR is scale/period sensitive.
- `TrialLedger` is append-only and digest-bound using `cpe.canonical.digest`: registering the identical record digest is idempotent; registering a different record with an existing `trial_id` or conflicting digest raises a conflict error. Trials are never deleted or edited. A family's trial count is the number of registered records in that family, including failed/discarded trials; trials cannot be omitted from the count.
- Sharpe is per-period `mean / sample_std` when computed from returns; annualisation is a reporting step only. DSR must never mix annualised and per-period Sharpe inputs.
- Expected maximum Sharpe under the null across `N` independent trials: `SR0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e)))` for `N >= 2`, where `V` is the variance of trial Sharpe ratios, `gamma` is the Euler-Mascheroni constant and `Phi^-1` is the standard normal quantile. For `N = 1` or `V = 0`, `SR0 = 0`.
- Deflated Sharpe Ratio: `DSR = Phi( (SR - SR0) * sqrt(T - 1) / sqrt(1 - skew*SR + ((kurtosis - 1)/4) * SR^2) )` with `T = n_observations`, `SR` the observed per-period Sharpe, `skew` and `kurtosis` of the return distribution. Require `T >= 2`, `N >= 1`, `V >= 0`, finite inputs and a strictly positive variance denominator; values are probabilities in [0, 1].
- Family evaluation via the ledger uses all registered trials in that family: `N = family count`, `V = sample variance (ddof=1)` of their `sharpe` values (0 when N=1), and the target record's own `sharpe`, `n_observations`, `skew`, `kurtosis`. Unknown family/trial or fewer than one trial raises an error.
- Interpretive guardrails: DSR is a screening statistic, not proof of edge, not a live-return forecast and not authorisation to trade. Paper/shadow evidence, realistic costs, benchmark comparison and independent review remain required. Financial research is advisory only: no bets, trades, broker keys or automatic promotion.
