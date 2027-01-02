# CPE-19 Volatility Calibration, Interval Coverage and Corrected EWMA Protocol (exploratory post-hoc)

Status: 2027-01-02. Exploratory post-hoc calibration/interval follow-up to CPE-18. Paper only; no trading, orders, credentials, staking or operational promotion.

## Frozen rules
- Reuse CPE-18 Coinbase daily OHLC data, six pairs, common dates 2023-07-13..2026-12-31, target next-day log high-low range, and exact train/validation/test split (train through 2024-12-31, validation 2025, test 2026). No test tuning.
- Base forecast: HAR OLS fitted on train only using features x1/x2/x3 from CPE-18. Validation residuals `actual - HAR prediction` define empirical central 50% (25th/75th percentiles, linear interpolation) and 80% (10th/90th) prediction intervals; apply the same validation residual offsets to test predictions. Report nominal vs empirical test coverage, average interval width and 80% Winkler interval score (`width + (2/0.2)*(lower-actual if actual<lower, actual-upper if actual>upper, else 0)`).
- Validation calibration: fit OLS `actual = a + b*HAR_prediction` on validation only; evaluate test MAE/RMSE/R2 for raw HAR vs validation-calibrated HAR.
- Corrected EWMA baseline: using CPE-18 EWMA variance `ev[t]`, define log-range-scale feature `w[t] = ln(2*sqrt(ln2*ev[t]))` (expected linear Parkinson range in log units; CPE-18 protocol's `0.5*ln(ev[t])` mixed log variance and log range). Fit linear calibration `actual = c + d*w[t]` on validation only, evaluate test MAE/RMSE/R2; compare against raw EWMA and HAR.
- All conclusions exploratory; no claim of tradable edge, no execution or promotion. Poor/negative results reported.
