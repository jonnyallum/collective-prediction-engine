# CPE-16 Crypto Time-Series Momentum Research Prototype Protocol (frozen engineering/research scope)

Status: frozen 2027-01-02. Research prototype only; paper/backtest evaluation, no trading, orders, broker/exchange credentials, staking, deployment or operational promotion.

## Purpose
Exercise the trading research harness (returns validation, cost stress, trial ledger, DSR, PBO, purged splits) on a real public daily market dataset: a simple spot-only, long/flat time-series momentum strategy across liquid crypto pairs. This is a falsifiable prototype, not a claim of edge or a route to live trading.

## Frozen data
- Source: Coinbase Exchange public daily candles (`api.exchange.coinbase.com/products/{PAIR}/candles?granularity=86400`), retrieved 2027-01-02; pairs BTC-USD, ETH-USD, SOL-USD, LTC-USD, XRP-USD, ADA-USD.
- Use complete UTC daily candles up to 2026-12-31; intersect calendar dates present for all six pairs; no forward-fill or imputation; record pair availability, row counts, date range, retrieval time and SHA-256 of extracted close/volume table. Raw candle responses are not committed to the repository.
- Research/personal use only according to source terms; no redistribution of raw data.

## Frozen strategy
- Daily close series `C[t,p]`. For lookback `L` in {21, 63, 126, 252} common observations: signal at close t is `C[t,p]/C[t-L,p] - 1`; target weight at close t is equal weight `1/N_active(t)` for each asset with positive signal, otherwise 0 (long/flat spot only; no shorting, leverage or derivatives). If no asset is active, all weights are 0 (cash).
- Rebalance daily at close t; the position earns next-day close-to-close return `C[t+1,p]/C[t,p] - 1`. Turnover at t is `sum_p abs(w[t,p] - w[t-1,p])`; gross daily return is `sum_p w[t,p] * r[t+1,p]`. Net return subtracts `turnover[t] * cost_bps / 10000`, with base cost 10 bps per turnover unit; cost stress at 0, 10, 25 and 50 bps.
- No lookahead: signal/weight at t uses close t and earlier only; return uses t+1; first L observations of each series are warmup.
- Chronological windows on the common date index: first 365 observations warmup (no strategy returns); validation = next 720 observations (used only to choose L and market-style diagnostics); test = all remaining observations through 2026-12-31 (untouched during selection). Selection: highest annualised Sharpe on validation net returns at 10 bps; exact ties choose smaller L.
- Metrics: CPE `performance_metrics` (365 periods/year) on daily net returns; `cost_stress`; DSR via `TrialLedger` family `crypto-tsmom` with the four validation trials (per-period Sharpe, n, sample skew, Pearson kurtosis) and `family_dsr` for the selected lookback; PBO via CPE `probability_of_backtest_overfitting` on the 720 x 4 validation net-return matrix with `n_blocks=8`. Test results are reported for the selected L with 0/10/25/50 bps cost stress and a simple buy-and-hold equal-weight benchmark over the same test window.
- No auto-trading, no orders, no API trading credentials. A negative result or NO-GO is a successful outcome.
