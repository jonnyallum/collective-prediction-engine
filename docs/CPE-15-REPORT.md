# CPE-15 Championship Closing-Market Benchmark (retrospective exploratory)

> Retrospective benchmark on already-observed seasons; protocol frozen after incidental sight of four 2026-27 scorelines. Not a fresh unseen holdout and not prospective evidence. Advisory research only: no betting, stakes or operational promotion.

## Provenance

- Historical model data: OpenFootball Championship 2010/11-2024/25, commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `0147ae45cd03939639b2319acd82bdc2563c14e0fb7a6cee948232f1c57322b7`, rows 7196.
- Team alias table digest `0d1c54ccf59116d9da7d91eea8a0747fdd29575bbc8d5f90cac3acf262bf9097`; retrieved `2027-01-02T02:45:00Z`.

- 2025-26: `https://www.football-data.co.uk/mmz4281/2526/E1.csv` SHA-256 `98954c319950f19158624b17a154ef1c56eb7b8d169ef317f28f06d11d0b9a74`, rows read 552, scored 552, exclusions 0, range 2025-08-08T19:00:00+00:00 to 2026-05-02T11:30:00+00:00.
- 2026-27: `https://www.football-data.co.uk/mmz4281/2627/E1.csv` SHA-256 `4176f6d84f7d628a56491f41f5be88a4ee45a36a144242f20b21ce6d8402cd12`, rows read 288, scored 288, exclusions 0, range 2026-08-14T19:00:00+00:00 to 2026-12-29T20:15:00+00:00.

## Frozen model

- Pipeline: frozen CPE-04c season-start rolling refit. Elo {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}; Dixon-Coles {'rho': 0.0, 'half_life_days': 1095, 'smoothing': 2.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}; form {'l2': 0.1, 'max_iter': 400, 'lr': 0.5}.
- Collective: linear weights [0.25, 0.25, 0.5], gamma 1.0, alpha 0.0; market de-vig proportional.
- Market weight selected on 2025-26 only: **1.0** (mean log loss 1.0412 over 21-point grid 0.00-1.00).

## 2025-26 metrics (n=552)

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|
| frequency | 552 | 0.6554 | 1.0819 | 0.4167 | 0.0121 |
| elo | 552 | 0.6536 | 1.0797 | 0.4167 | 0.0559 |
| dixon_coles | 552 | 0.6632 | 1.0938 | 0.4167 | 0.0601 |
| form_logistic | 552 | 0.6535 | 1.0792 | 0.4330 | 0.0270 |
| collective | 552 | 0.6534 | 1.0792 | 0.4239 | 0.0437 |
| market | 552 | 0.6283 | 1.0412 | 0.4638 | 0.0335 |
| combined_selected_weight | 552 | 0.6283 | 1.0412 | 0.4638 | 0.0335 |
| combined_fixed_050 | 552 | 0.6348 | 1.0525 | 0.4529 | 0.0133 |

### Paired comparisons vs market (2025-26)

| Challenger | Brier diff (market - challenger) + 95% CI | Log-loss diff (challenger - market) + 95% CI |
|---|---|---|
| collective_vs_market | -0.02514 [-0.03799, -0.01070] | +0.03800 [+0.01912, +0.05741] |
| combined_selected_vs_market | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| combined_fixed_050_vs_market | -0.00653 [-0.01279, +0.00041] | +0.01124 [+0.00190, +0.02071] |

## 2026-27 metrics (n=288)

| Model | n | Brier | Log loss | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|
| frequency | 288 | 0.6547 | 1.0814 | 0.4236 | 0.0043 |
| elo | 288 | 0.6838 | 1.1238 | 0.3924 | 0.0821 |
| dixon_coles | 288 | 0.6723 | 1.1061 | 0.3958 | 0.0635 |
| form_logistic | 288 | 0.6671 | 1.0970 | 0.3715 | 0.0795 |
| collective | 288 | 0.6707 | 1.1024 | 0.3924 | 0.0741 |
| market | 288 | 0.6378 | 1.0551 | 0.4618 | 0.0337 |
| combined_selected_weight | 288 | 0.6378 | 1.0551 | 0.4618 | 0.0337 |
| combined_fixed_050 | 288 | 0.6464 | 1.0677 | 0.4167 | 0.0394 |

### Paired comparisons vs market (2026-27)

| Challenger | Brier diff (market - challenger) + 95% CI | Log-loss diff (challenger - market) + 95% CI |
|---|---|---|
| collective_vs_market | -0.03290 [-0.05764, -0.00896] | +0.04730 [+0.01381, +0.08158] |
| combined_selected_vs_market | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| combined_fixed_050_vs_market | -0.00864 [-0.02090, +0.00289] | +0.01254 [-0.00431, +0.02982] |

## Decision

- Collective beats market on 2026-27 by both Brier and log-loss 95% CI: **False**
- Combined with selected market weight beats market on 2026-27 by both CIs: **False**
- Combined with fixed 0.50 market weight beats market on 2026-27 by both CIs: **False**
- Retrospective exploratory benchmark only. No betting, stake, deployment or operational promotion.

## What this means

- **Market consensus is materially stronger than the frozen collective model.** On 2026-27 (n=288): market log loss 1.0551 / Brier 0.6378 vs collective 1.1024 / 0.6707; the collective is worse on both proper scores with paired 95% intervals excluding zero.
- The market weight selected on 2025-26 collapsed to **1.0 (market only)**. The combined-selected model is therefore identical to the market and adds no incremental value. A fixed 50/50 market+model pool lands between the two (2026-27 log loss 1.0677 / Brier 0.6464) and still trails the market.
- Next engineering direction: make the de-vigged market probability a first-class input and search for features/models that add incremental skill conditional on the market; retain the market benchmark as the primary bar. The engine is not yet at market level and nothing is promoted.
- **Correction (CPE-17):** `AvgH/AvgD/AvgA` are pre-match average odds, not closing. True closing-average columns `AvgCH/AvgCD/AvgCA` are slightly stronger (2026-27 Brier 0.6362 / log loss 1.0524 vs pre-match 0.6378 / 1.0551); the gap to the collective is unchanged in direction and slightly wider. See `docs/CPE-17-REPORT.md`.
