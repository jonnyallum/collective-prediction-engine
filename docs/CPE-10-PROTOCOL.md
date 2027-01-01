# CPE-10 Horse-Racing Shadow Forecast Ledger Protocol (frozen engineering scope)

Status: frozen 2027-01-01 before any horse-racing forecast or outcome is recorded or evaluated. Research tooling only; no betting, wagering, account credentials, automated execution or operational promotion.

## Scope
- Build Python stdlib-only append-only shadow forecast and outcome reconciliation machinery for multi-runner horse races, reusing the CPE-06 race contracts and scoring functions.
- This increment adds ledger mechanics only. It does not acquire data, call APIs, inspect racing outcomes, fit weights or authorise stakes.
- The first real use will be a licensed/free-plan point-in-time racing pilot; the ledger must be frozen for every forecast before the off and must retain poor forecasts.

## Frozen rules
- A `RacingForecastRecord` binds: immutable CPE-06 `RaceForecast` base fields (`race_id`, UTC `off_time`, `cutoff`, `issued_at` with `cutoff <= issued_at <= off_time`, runner probability simplex, `model_label`), plus non-empty `model_version`, `data_digest`, `provenance_digest`, and a canonical `digest` computed over all fields except `digest`. Invalid identifiers, times, probabilities or missing digests raise `RacingShadowError`.
- The ledger is append-only. Forecast key is `(race_id, model_label, model_version)`. Issuing the identical digest again is idempotent; a different record with the same key raises `RacingShadowConflictError`. All forecasts for one `race_id` must share the same UTC `off_time`; a different off time raises conflict. A forecast cannot be issued for a race that already has an outcome.
- Model and market forecasts for a comparison must be issued as separate labels/versions (for example `market` / `devig-v1`) with their own immutable snapshots. No silent overwrite or retroactive edits are allowed.
- `resolve(race_id, status, known_at, winner=None)`:
  - Requires at least one issued forecast for `race_id`, UTC-aware `known_at` with `known_at >= off_time`, and status in `RESOLVED`, `LATE`, `UNRESOLVED`, `CANCELLED`.
  - `RESOLVED`/`LATE` require a non-empty official `winner` present in the runner set of every forecast issued for that race; `UNRESOLVED`/`CANCELLED` must not carry a winner. Duplicate identical outcomes are idempotent; conflicting outcomes raise `RacingShadowConflictError`.
  - The winner comes from the official result supplied to the ledger, never from model output or market prices.
- Scoring: `score()` returns a report keyed by `f"{model_label}@{model_version}"`. For each group report status counts (`RESOLVED`, `LATE`, `UNRESOLVED`, `CANCELLED`, `PENDING`) and CPE-06 mean race log loss, mean Brier, mean winner probability and top-pick accuracy over `RESOLVED` and `LATE` only. `UNRESOLVED`/`CANCELLED` are counted but excluded from metric denominators; PENDING forecasts are counted and unscored. Poor forecasts are never removed. Metrics are None when no scored races exist.
- `compare_to_baseline(model_label, model_version, baseline_label="market", baseline_version="devig-v1")`: both groups must have exactly the same set of race IDs, same UTC `off_time`, same `cutoff` and same `issued_at` per race, and identical runner sets. Uses `cpe.racing.paired_log_loss_bootstrap` over RESOLVED/LATE races only; returns both groups' score reports plus `comparison` (`n`, `mean_difference`, `ci_low`, `ci_high`, `samples`), with negative difference meaning model has lower log loss than baseline. Missing/unmatched or mismatched snapshots raise `RacingShadowError`.
- No automatic weight promotion, calibration refit, market-weight update, model approval or operational use follows from scores. Research only: no bets, stakes, bots, broker/exchange credentials or execution. A documented NO-GO or market-only result (for example fitted weight collapsing to the market) is a valid successful outcome.
