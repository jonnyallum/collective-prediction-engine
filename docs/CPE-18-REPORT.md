# CPE-18 Crypto Range-Based Volatility Forecasting Research Prototype (paper only)

> Research prototype testing next-day high-low log range forecasting from Coinbase daily OHLC candles. Paper only; no trading, orders, credentials or operational promotion.

## Provenance and splits

- Source: Coinbase Exchange public daily candles (api.exchange.coinbase.com); pairs BTC-USD, ETH-USD, SOL-USD, LTC-USD, XRP-USD, ADA-USD; retrieved 2027-01-02T05:05:00Z. Common dates 1268 (2023-07-13 to 2026-12-31); OHLC table SHA-256 `c8c6b81c77e2ded49014c786cb34d749bed195c4c6c9a2d16327087c2084fd74`.
- Rows: train 3090 (2023-08-05 to 2024-12-31), validation 2190 (2025-01-01 to 2025-12-31), test 2190 (2026-01-01 to 2026-12-31).
- HAR coefficients: {"intercept": 0.009680554715303099, "x1": 0.2989817090718069, "x2": 0.21095095926703222, "x3": 0.32083512458999}.

## Validation metrics

| Model | n | MAE | RMSE | Correlation | R2 vs mean |
|---|---:|---:|---:|---:|---:|
| rolling22 | 2190 | 0.0261 | 0.0417 | 0.3167 | 0.0749 |
| last | 2190 | 0.0281 | 0.0462 | 0.4312 | -0.1371 |
| ewma | 2190 | 3.2730 | 3.2923 | 0.3782 | -5760.8943 |
| har | 2190 | 0.0233 | 0.0385 | 0.4643 | 0.2141 |

## Test metrics

| Model | n | MAE | RMSE | Correlation | R2 vs mean |
|---|---:|---:|---:|---:|---:|
| rolling22 | 2190 | 0.0200 | 0.0309 | 0.3183 | 0.0789 |
| last | 2190 | 0.0225 | 0.0340 | 0.4438 | -0.1127 |
| ewma | 2190 | 3.4970 | 3.5097 | 0.3578 | -11861.5392 |
| har | 2190 | 0.0190 | 0.0285 | 0.4682 | 0.2166 |

Validation-selected model (lowest MAE): **har**.

## What this means

- **HAR OLS is the validation-selected model and beats the naive rolling baselines out of sample.** On 2026 test (2,190 pair-days): HAR MAE 0.0190 / RMSE 0.0285 / correlation 0.468 / R2 0.2166 vs rolling22 MAE 0.0200 / RMSE 0.0309 / correlation 0.318 / R2 0.0789 and last-day range MAE 0.0225 / R2 -0.1127. This demonstrates real volatility clustering and forecastable intraday range magnitude, unlike the directional TSMOM prototype which was NO-GO.
- **EWMA baseline caveat:** the frozen protocol defined `0.5*ln(ev)` as the next-day log-range forecast, which mixes log-variance and log-range scales (log volatility is negative while log range is positive); its huge error is a specification/unit mismatch, not evidence about volatility clustering. The meaningful comparisons are HAR versus rolling22 and last-day range; a future protocol should forecast log range directly or calibrate the scale.
- Paper-only research result; nothing promoted, no trading/orders, no raw candle data committed. Potential future use: volatility-aware position sizing, risk overlays or interval forecasts after a corrected calibration protocol.
