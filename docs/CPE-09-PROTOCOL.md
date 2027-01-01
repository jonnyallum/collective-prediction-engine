# CPE-09 Cost-Aware Return Series Evaluation Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any financial return series is evaluated. Research tooling only; no trading, orders, broker credentials, market data acquisition or investment advice.

## Scope
- Build Python stdlib-only return-series performance and cost-stress primitives for the financial/trading research phase: simple periodic returns validation, equity curve, total/annualised return, annualised volatility, Sharpe ratio, maximum drawdown, cost-adjusted returns and a cost-stress table.
- This increment adds accounting/statistics only. It does not implement a strategy, acquire market data, backtest a trading rule, connect a broker or place orders.
- Metrics must be computed on net periodic simple returns, never on price levels or annualised inputs disguised as periods.

## Frozen rules
- `validate_returns(returns)`: non-empty sequence/iterable of finite non-bool real numbers, each strictly greater than -1 (simple periodic return; -100% or worse is rejected). Preserve order; reject strings/bytes and non-finite values.
- `equity_curve(returns, initial=1.0)`: `initial` finite non-bool real > 0; return tuple of length `n+1` starting at `initial`, each next value `prev * (1 + r)`.
- `performance_metrics(returns, periods_per_year=252, risk_free_per_period=0.0)`:
  - Validate returns; `periods_per_year` finite non-bool real > 0; `risk_free_per_period` finite non-bool real (per-period, not annualised).
  - `n_periods`: integer count. `total_return`: `prod(1+r) - 1`. `annualized_return`: `(1 + total_return) ** (periods_per_year / n) - 1` (None if the base would be non-positive).
  - `annualized_volatility`: sample standard deviation (ddof=1) of returns times `sqrt(periods_per_year)`; None when `n < 2`.
  - `sharpe_ratio`: `((mean(returns) - risk_free_per_period) / sample_std) * sqrt(periods_per_year)`; None when `n < 2` or sample_std is 0.
  - `max_drawdown`: maximum peak-to-trough decline of the equity curve as a positive fraction in `[0, 1]`, e.g. 0.2 for a 20% drawdown; 0.0 for a monotonically increasing curve. Include the initial equity point as first peak.
  - `calmar_ratio`: `annualized_return / max_drawdown` when max_drawdown > 0 and annualized_return is not None, else None.
  - Return dict keys exactly: `n_periods`, `total_return`, `annualized_return`, `annualized_volatility`, `sharpe_ratio`, `max_drawdown`, `calmar_ratio`.
- `cost_adjusted_returns(returns, turnover, cost_bps)`: `turnover` same length as returns, finite non-bool reals >= 0 (fraction of portfolio traded per period); `cost_bps` finite non-bool real >= 0; each adjusted return is `r - turnover_i * cost_bps / 10000`; each adjusted return must remain > -1 else error. Original inputs never mutated.
- `cost_stress(returns, turnover, cost_bps_levels=(0.0, 5.0, 10.0, 25.0, 50.0), periods_per_year=252, risk_free_per_period=0.0)`: non-empty iterable of unique finite non-bool cost levels >= 0; validate lengths/values; return tuple of dicts each containing `cost_bps` plus the `performance_metrics` keys for the cost-adjusted series. Deterministic in the supplied order. Costs are a stress model, not a claim of real fills, borrow, funding, taxes or slippage distribution.
- Advisory only: performance on any series is not evidence of live edge, not authorisation to trade and not a forecast. Use alongside the trial ledger/DSR, benchmark comparison, shadow ledger and independent review.
