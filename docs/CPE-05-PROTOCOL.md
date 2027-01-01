# CPE-05 Prospective Shadow Forecast Ledger Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before CPE-05 shadow-ledger simulation run.

## Scope
- Build the immutable prospective shadow-forecast and outcome-reconciliation machinery required for CPE-05.
- The first run is a **retrospective mechanics simulation** over an already-observed holdout (English Championship split used in CPE-04c) using the frozen CPE-04 collective pipeline. It is not a new fresh-performance claim; its scores should reproduce the confirmed collective result.
- Real prospective shadow operation requires future unplayed fixtures, immutable issuance before kickoff, then outcome resolution when official results are available; no bets, trades or operational decisions are authorised.

## Frozen shadow rules
- `UpcomingFixture` requires fixture_id, UTC kickoff, distinct non-empty home/away teams.
- Forecast issuance requires `observation_cutoff <= issued_at <= kickoff`, valid probabilities summing to 1 over home/draw/away, baseline probabilities, model/data/provenance digests, and a current immutable weight version. Duplicate same fixture/model version must be idempotent if digest matches; conflicting duplicate refused.
- Forecast snapshots are immutable and digest-bound via canonical JSON; corrections require a new linked version, never silent overwrite.
- Outcome reconciliation requires matching final fixture identity/teams/kickoff, `known_at >= kickoff`, and terminal status RESOLVED/LATE with valid actual outcome or UNRESOLVED/CANCELLED tracked separately. Ledger derives actual outcome from final fixture score, not model output.
- Scoring: all RESOLVED and LATE forecasts are scored; UNRESOLVED and CANCELLED are reported in counts but excluded from Brier/log-loss denominators. Poor forecasts are never dropped.
- Weight learning is proposal-only: immutable proposal with base version, proposed simplex weights and non-empty evidence digest; applying creates an append-only new version; rollback creates a new version carrying earlier weights. No automatic promotion from shadow scores.
- Same metrics/thresholds from CPE-03 are reported for the retrospective simulation; advisory only, no betting/deployment.
