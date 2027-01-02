# CPE-17 Closing-Odds Correction and Market-Residual Follow-up (exploratory post-hoc)

> Post-hoc correction and exploratory follow-up to CPE-15. Not a fresh holdout and not prospective evidence. Advisory research only: no betting, stakes, deployment or promotion.

## Correction to CPE-15

CPE-15 used `AvgH/AvgD/AvgA` from football-data.co.uk and described them as average closing odds. In these files `AvgH/AvgD/AvgA` are average pre-match odds; the true closing-average columns are `AvgCH/AvgCD/AvgCA`. The CPE-15 numbers for "market" were therefore the pre-match average market, not closing. The collective numbers are unchanged; the market is slightly stronger when scored on true closing averages.

| 2025-26 (n=552) | Brier | Log loss | Accuracy | ECE |
|---|---:|---:|---:|---:|
| Market pre-match average (AvgH) | 0.6283 | 1.0412 | 0.4638 | 0.0335 |
| Market true closing average (AvgCH) | **0.6280** | **1.0408** | n/a | n/a |
| Collective (CPE-15) | 0.6534 | 1.0792 | 0.4239 | 0.0437 |

| 2026-27 to 29/12 (n=288) | Brier | Log loss | Accuracy | ECE |
|---|---:|---:|---:|---:|
| Market pre-match average (AvgH) | 0.6378 | 1.0551 | 0.4618 | 0.0337 |
| Market true closing average (AvgCH) | **0.6362** | **1.0524** | n/a | n/a |
| Collective (CPE-15) | 0.6707 | 1.1024 | 0.3924 | 0.0741 |

The honest conclusion is unchanged and slightly sharper: the collective is materially below the closing market on both proper scores in both seasons.

## Exploratory market-residual follow-up

Data: football-data.co.uk E1 2022-23..2026-27, 1,656 training matches (2022-23..2024-25), 552 validation (2025-26), 288 test (2026-27); both open AvgH and closing AvgCH columns present, no missing rows. Features computed strictly pre-match sequentially: closing-market log-odds offset, open-to-close log-odds movement relative to draw, Elo difference and mean (K=20, home advantage 50), rolling last-5 points/goal-difference/shots-on-target differences. L2 softmax residual fitted on train; validated and tested without tuning on test.

| Model (with closing-market offset) | 2025-26 val log loss / Brier | 2026-27 test log loss / Brier |
|---|---:|---:|
| Closing market only | 1.0408 / 0.6280 | **1.0524 / 0.6362** |
| + movement residual (L2 50) | 1.0411 / 0.6283 | 1.0537 / 0.6372 |
| + Elo residual (L2 50) | 1.0406 / 0.6277 | 1.0530 / 0.6362 |
| + movement + Elo (L2 50) | 1.0409 / 0.6280 | 1.0543 / 0.6372 |
| + all features (L2 50) | 1.0436 / 0.6295 | 1.0561 / 0.6385 |

The Elo residual marginally improved validation log loss (1.0406 vs 1.0408) but did not improve test log loss (1.0530 vs 1.0524). Movement and all-feature residual models were worse on both proper scores. No variant beat the true closing market out of sample.

## Decision

- CPE-15 market numbers are corrected here to true closing averages; gap to collective is unchanged in direction and slightly larger.
- No market-residual variant is promoted. No betting, stake, deployment or claims of edge.
- Next useful work is genuinely additional point-in-time information (xG, lineups/injuries, odds/trading-volume microstructure) rather than reusing the same match results.
