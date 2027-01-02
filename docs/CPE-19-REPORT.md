# CPE-19 Volatility Calibration, Intervals and Corrected EWMA (exploratory post-hoc)

> Exploratory post-hoc follow-up to CPE-18 on the same Coinbase daily OHLC data. Paper only; no trading, orders, credentials or promotion.

## HAR calibration and test scores (2026, n=2190)

- Raw HAR test: MAE 0.0190, RMSE 0.0285, correlation 0.4682, R2 0.2166.
- Validation-calibrated HAR (actual = 0.0048 + 0.9249 * pred) test: MAE 0.0193, RMSE 0.0286, correlation 0.4682, R2 0.2139.
- Validation residual quantiles q10=-0.0307, q25=-0.0197, q75=0.0116, q90=0.0381.

## Test interval coverage

| Nominal | Empirical coverage | Avg width | Mean Winkler score |
|---:|---:|---:|---:|
| 50% | 0.5986 | 0.0313 | n/a |
| 80% | 0.8703 | 0.0688 | 0.0988 |

## Corrected EWMA baseline

- Scale constant 0.5099; validation calibration actual = 0.1803 + 0.0443 * w.
- Test calibrated EWMA: MAE 0.0198, RMSE 0.0302, correlation 0.3578, R2 0.1216.

## What this means

- **HAR remains the best volatility forecaster.** Raw HAR test MAE 0.0190 / R2 0.2166 beats corrected-calibrated EWMA MAE 0.0198 / R2 0.1216; validation-level calibration slightly worsens HAR test MAE to 0.0193 (no bias correction needed; the raw model generalises).
- **Residual-quantile intervals are conservative, not anti-conservative:** 50% intervals cover 59.9% of test days (average width 0.0313), 80% intervals cover 87.0% (average width 0.0688, mean Winkler 0.0988). That is usable for risk intervals, though slightly too wide.
- The corrected EWMA now uses the proper log-range scale and validation calibration; it is a fairer baseline than CPE-18's mis-specified EWMA and still loses to HAR. This remains paper-only research; no execution or promotion.
