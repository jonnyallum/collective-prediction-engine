# CPE-16 Crypto Time-Series Momentum Research Prototype (paper only)

> Research prototype exercising CPE performance, cost-stress, trial-ledger/DSR and PBO tools on public Coinbase daily candles. Not a live strategy and not investment advice; no trading, orders, credentials or promotion.

## Provenance

- Source: Coinbase Exchange public daily candles (api.exchange.coinbase.com); pairs BTC-USD, ETH-USD, SOL-USD, LTC-USD, XRP-USD, ADA-USD; retrieved 2027-01-02T04:00:00Z.
- Common dates: 1268 (2023-07-13 to 2026-12-31); close table SHA-256 `e93ecf9e0ecdffebb96deb13832de84133d6f8954a915bbd58ae03e0fc96df0a`.
- Pair rows: {'BTC-USD': 2191, 'ETH-USD': 2191, 'SOL-USD': 2024, 'LTC-USD': 2191, 'XRP-USD': 1287, 'ADA-USD': 2115}; raw responses not committed to the repository.

## Strategy and windows

- long/flat spot-only time-series momentum, daily equal weight among active; lookbacks [21, 63, 126, 252]; base cost 10 bps per turnover unit; no shorting/leverage/derivatives.
- Warmup 365; validation 720 (2024-07-13 to 2026-07-02); test 182 (2026-07-03 to 2026-12-31).
- Selected lookback on validation annualised Sharpe: **126**.

## Validation metrics at 10 bps

| Lookback | n | Total return | Ann. return | Ann. vol | Sharpe | Max DD |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 720 | -0.2374 | -0.1284 | 0.5482 | 0.0266 | 0.6275 |
| 63 | 720 | -0.0337 | -0.0172 | 0.5231 | 0.2290 | 0.5696 |
| 126 | 720 | 0.1922 | 0.0932 | 0.5441 | 0.4325 | 0.4782 |
| 252 | 720 | 0.0105 | 0.0053 | 0.5986 | 0.3039 | 0.5356 |

## Test cost stress for selected lookback

| Cost bps | n | Total return | Ann. return | Ann. vol | Sharpe | Max DD | Calmar |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 182 | -0.2364 | -0.4178 | 0.3659 | -1.2937 | 0.3735 | -1.1187 |
| 10 | 182 | -0.2500 | -0.4384 | 0.3658 | -1.3925 | 0.3744 | -1.1710 |
| 25 | 182 | -0.2700 | -0.4680 | 0.3658 | -1.5402 | 0.3772 | -1.2408 |
| 50 | 182 | -0.3022 | -0.5140 | 0.3662 | -1.7846 | 0.3841 | -1.3384 |

## Test metrics by lookback at 10 bps (exploratory, not selected)

| Lookback | Total return | Ann. return | Ann. vol | Sharpe | Max DD |
|---:|---:|---:|---:|---:|---:|
| 21 | 0.0706 | 0.1467 | 0.4145 | 0.5333 | 0.2692 |
| 63 | 0.1644 | 0.3569 | 0.4052 | 0.9512 | 0.2283 |
| 126 | -0.2500 | -0.4384 | 0.3658 | -1.3925 | 0.3744 |
| 252 | -0.3105 | -0.5255 | 0.2208 | -3.2615 | 0.3179 |

Buy-and-hold equal-weight benchmark over the same test dates (gross): total return -0.2306, annualised return -0.4089, annualised vol 0.5613, Sharpe -0.6556, max drawdown 0.5240.

## Multiple-testing diagnostics (validation only)

- Trial ledger: 4 lookbacks counted in family `crypto-tsmom`.
- DSR for selected lookback: 0.6405 (expected max Sharpe 0.0094).
- PBO on 720 x 4 validation net-return matrix, 8 blocks: 0.6571 across 70 splits.

## Decision

- Paper-only research prototype, **not promoted**, no trading or orders. Judge any apparent edge against costs, the equal-weight benchmark, DSR and PBO; a negative result is valid.

## What this means

- The validation-selected lookback (126) had positive validation Sharpe 0.4325 but failed badly in the 182-day test: net total return -25.0%, annualised Sharpe -1.39 at 10 bps (gross Sharpe -1.29). Other lookbacks (21 and 63) were positive in this short test, but they were not selected and are exploratory only.
- PBO on the 720 x 4 validation matrix was 0.6571 (high overfitting probability) and DSR for the selected trial was 0.6405. The equal-weight buy-and-hold benchmark was also negative in the test period (total return -23.1%, Sharpe -0.66), but the selected strategy underperformed it.
- No edge is established. The honest conclusion is NO-GO for this simple crypto TSMOM prototype; keep paper-only, do not trade, and do not tune on the test window.
