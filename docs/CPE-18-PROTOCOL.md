# CPE-18 Crypto Range-Based Volatility Forecasting Research Prototype Protocol (frozen engineering/research scope)

Status: frozen 2027-01-02. Research prototype/paper only; no trading, orders, broker/exchange credentials, staking, deployment or operational promotion.

## Purpose
Exercise the prediction engine on a second trading research task: forecasting next-day intraday volatility magnitude from past daily OHLC ranges. This is a risk/volatility forecasting test, not a directional return or execution claim.

## Frozen data and target
- Source: Coinbase Exchange public daily candles for BTC-USD, ETH-USD, SOL-USD, LTC-USD, XRP-USD, ADA-USD, retrieved 2027-01-02; complete UTC daily candles up to 2026-12-31; common calendar dates present for all six pairs; no forward-fill or imputation. Record row counts, date range, retrieval time and SHA-256 of the extracted OHLC table; raw responses are not committed.
- Target at date t+1: `y[t+1] = ln(high[t+1] / low[t+1])`, the log daily high-low range.
- Features known at close t: `x1[t] = ln(high[t]/low[t])`; `x2[t] = mean of x1 over the last 5 observations ending t`; `x3[t] = mean of x1 over the last 22 observations ending t`; `x4[t] = ln(abs(close[t]/close[t-1]-1) + 1e-6)` (prior absolute close-to-close return). No future information.
- Warmup: first 22 observations excluded. Common index split chronologically: train through 2024-12-31; validation 2025-01-01..2025-12-31; test 2026-01-01..2026-12-31. No test tuning.

## Frozen models
1. Baseline `rolling22`: forecast y[t+1] = x3[t] (22-day rolling mean log range).
2. Baseline `last`: forecast y[t+1] = x1[t] (previous-day log range).
3. `ewma`: Parkinson variance v[t] = (ln(high/low))^2 / (4 ln 2); EWMA variance `ev[t] = lam*ev[t-1] + (1-lam)*v[t]` with lam=0.94, initialised with v at first warmup observation; forecast next-day log range = `0.5*ln(ev[t])`.
4. `har`: OLS linear regression of y[t+1] on intercept, x1[t], x2[t], x3[t] fitted on train only (normal equations solved by Gaussian elimination; no external libraries). Predictions are log range; no clipping except finite check.
- Model selection: lowest pooled validation MAE; ties choose simplest baseline order rolling22, last, ewma, har. Report validation and test MAE, RMSE, Pearson correlation and out-of-sample R2 vs test mean for all models and selected model, pooled across assets and per asset. No claims of tradable edge; no execution.
