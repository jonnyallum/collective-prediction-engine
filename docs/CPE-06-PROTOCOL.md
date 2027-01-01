# CPE-06 Horse Racing Domain Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any horse-racing data inspection or evaluation. Research only; no betting, wagering, automated execution or operational decisions.

## Scope
- Build the first horse-racing domain layer for the Collective Prediction Engine in Python stdlib only: multi-runner probability validation, market odds de-vigging, proper scoring and race-clustered paired bootstrap comparison.
- This increment adds domain contracts and offline evaluation functions only. It does not acquire racing data, call APIs, scrape websites or inspect racing outcomes.
- A separate data pilot (GB Flat, 5–16 runners, licensed/free-plan sources only) will follow only after a time-stamped, point-in-time snapshot and licence check pass.

## Frozen domain rules
- A race is a finite probability simplex over named runners: probabilities must be finite, non-negative, non-empty and sum to 1 within 1e-9. Runner order must not affect scores.
- `RaceForecast` binds a unique `race_id`, UTC `off_time`, UTC `cutoff` and `issued_at` with `cutoff <= issued_at <= off_time`, the runner probability map, and an optional model label. Invalid, missing or duplicate runner labels are rejected.
- `RaceResult` binds the same `race_id` and `off_time`, UTC `known_at` with `known_at >= off_time`, an official winner who must be present in the forecast runner set, and an optional settlement status (`OFFICIAL` default, `AMENDED`, `ABANDONED`). ABANDONED races are tracked and excluded from scoring; AMENDED results are scored as final official outcome.
- Market baseline conversion from decimal odds: require finite odds strictly greater than 1; implied probability is `1 / odds`; de-vig proportionally to sum to 1 and expose overround (`sum(1/odds) - 1`). Raw odds or BSP must never be used as a model feature; the de-vigged market probability at the same cutoff is the baseline forecaster.
- Scoring:
  - Primary metric per race: natural-log loss `-ln(p_winner)` using the forecast probability for the official winner. Mean race log loss is the arithmetic mean across scored races.
  - Secondary per race: multi-class Brier score `sum_i (p_i - y_i)^2`; mean Brier across scored races; mean probability assigned to winner; top-pick accuracy (highest-probability runner equals winner; ties resolved as miss unless unique argmax).
  - Poor forecasts are never dropped; only ABANDONED races are excluded and counted separately. A missing forecast for a result or missing result for a forecast raises an error rather than silently shrinking the denominator.
- Paired comparison: compare two forecasters on the same race set using per-race log-loss differences (model minus baseline; negative means model better). Report mean difference and a deterministic seeded race-clustered percentile bootstrap 95% confidence interval by resampling races with replacement. No p-hacking, no optional stopping, no multiple refits.
- Pre-declared first pilot gates (for the later data phase, not evaluated here):
  - Primary universe: GB Flat only, fields 5–16 runners, primary cutoff T−30 minutes; diagnostic cutoff T−5 minutes.
  - Minimum evaluation set: 1,000 scored races, or the full pre-registered window, with a sealed chronological holdout; races with a non-runner after the primary cutoff are excluded from the primary scoring set and analysed separately.
  - GO requires model+market to beat market-only out of sample on mean race log loss with the upper bound of the paired race-clustered 95% CI below zero. ROI at SP/BSP after commission is secondary and noisy; no betting or capital deployment is authorised by any result.
- Advisory only: no bets, trades, account credentials, automatic weight promotion or operational promotion. A documented NO-GO is a valid successful outcome.
