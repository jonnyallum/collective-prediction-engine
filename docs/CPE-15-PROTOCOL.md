# CPE-15 Championship 2025-26 and 2026-27 Closing-Market Benchmark Protocol (frozen engineering/research scope)

Status: frozen 2027-01-02. Retrospective exploratory benchmark on already-observed seasons; not a fresh unseen holdout. Advisory research only; no betting, staking, account credentials or operational promotion.

## Purpose
Measure the frozen collective football pipeline against the bookmaker consensus (de-vigged closing/average odds), and test a simple log-linear market+model pool, on post-training English Championship seasons. The research question is whether the engine is at or above market level on proper scoring rules, not whether it beats a weak statistical baseline.

## Frozen data and provenance
- Model-training history: pinned OpenFootball Championship CSV from CPE-04c, seasons 2010/11-2024/25, 7,196 completed fixtures, CSV SHA-256 `0147ae45cd03939639b2319acd82bdc2563c14e0fb7a6cee948232f1c57322b7`, CC0 1.0 Universal.
- Market/outcome benchmark: football-data.co.uk English Championship (`E1`) season CSVs for 2025-26 and 2026-27 as retrieved 2027-01-02; use full-time score and average closing bookmaker odds `AvgH`, `AvgD`, `AvgA` when present; de-vig proportionally. Record source URL, retrieval time, CSV SHA-256 and match counts; do not redistribute raw odds rows in the repository report.
- Team names are mapped from football-data short names to OpenFootball canonical names with a deterministic alias table frozen before scoring; unmapped or missing-odds matches are excluded and counted, never dropped silently. The mapping and exclusions are reported.
- Seasons are evaluated separately: 2025-26 (validation for choosing market weight only) and 2026-27 matches played through 2026-12-29 (benchmark test); no model hyperparameter tuning on these seasons. Protocol was frozen after incidental sight of four 2026-27 scorelines while checking live fixture availability, so all results are explicitly retrospective/exploratory.

## Frozen model
- Refit the CPE-04c collective pipeline with its already-selected settings on all data then available before each season (season-start rolling refit):
  - 2025-26: fit on the 7,196 historical matches through 2024-25.
  - 2026-27: fit on historical + mapped completed 2025-26 matches; no within-season updates.
- Frozen settings: Elo initial 1500, home advantage 50, k 10, draw base 0.32; Dixon-Coles rho 0, half-life 1095 days, smoothing 2, max_iter 200, tol 1e-9, max_goals 10; form logistic l2 0.1, max_iter 400, lr 0.5; linear collective weights Elo 0.25 / Dixon-Coles 0.25 / form 0.5, gamma 1.0, alpha 0.0; frequency baseline smoothing 1.0 on the same history.
- Market baseline: de-vigged average bookmaker probabilities at the same fixture. Combined challenger: `cpe.pooling.log_pool(model_probs, market_probs, w)` with a single scalar market weight `w` chosen only on 2025-26 from grid 0.00..1.00 step 0.05 by minimum mean log loss, tie to larger market weight; then frozen for 2026-27. Also report simple fixed 0.50 market weight as a sanity check without selection.

## Frozen evaluation
- Primary metric: mean natural-log loss per match over scored matches; secondary: Brier score, accuracy, ECE (10 bins).
- Paired comparisons over identical matches: model minus market and combined minus market log-loss difference with deterministic race/fixture-clustered bootstrap (resamples 2000, seed 20270101) 95% intervals; negative difference means challenger better. Report Brier differences and whether collective beats market on 2026-27 held-out set.
- No automatic promotion, no betting/staking, no operational use. A market-only or NO-GO result is a valid successful outcome and must be reported honestly.
