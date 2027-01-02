# CPE-17 Closing-Odds Correction and Market-Residual Follow-up (exploratory post-hoc protocol)

Status: 2027-01-02. Exploratory post-hoc correction/follow-up; not a pre-registered fresh holdout, not betting or operational authority.

## Purpose
Correct the CPE-15 record: the football-data.co.uk fields `AvgH/AvgD/AvgA` used in CPE-15 are average pre-match odds, while the same files also contain true closing-average fields `AvgCH/AvgCD/AvgCA`. Re-evaluate the market benchmark using true closing averages on the same 2025-26 and 2026-27 Championship data and record an exploratory check of whether odds movement (open-to-close log-odds drift) or sequential Elo/form/shots features add incremental skill conditional on the closing market.

## Frozen correction rules
- Same football-data.co.uk E1 2025-26 and 2026-27 CSVs and hashes as CPE-15; same team aliases and matches; no raw odds rows committed.
- De-vig proportional for odds triplets. True closing market = `AvgCH/AvgCD/AvgCA`; pre-match open market = `AvgH/AvgD/AvgA`. Both are scored on 2025-26 (n=552) and 2026-27 through 29/12/2026 (n=288) with Brier, log loss, accuracy and ECE.
- Follow-up residual feature test: football-data E1 2022-23 through 2026-27 (AvgH and AvgCH both present, zero missing rows); fit 2022-23..2024-25 (1,656 matches), validate 2025-26 (552), test 2026-27 (288). Sequential pre-match features (no leakage): market closing log-probability offset; movement = closing log-odds minus opening log-odds relative to draw; Elo difference/mean with K=20 home adv 50 updated after each match; rolling last-5 points/goal-difference/shots-on-target difference; L2-regularised softmax residual fitted by deterministic gradient descent. Evaluate proper scores against closing-only market. Any result is exploratory and not promoted.
- No betting, staking, promotion, deployment or claims of edge; negative results reported.
