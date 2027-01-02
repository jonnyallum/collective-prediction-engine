# CPE-21 Racing Snapshot CSV Ingestion and Market Baseline Protocol (frozen engineering scope)

Status: frozen 2027-01-02 before any real racing snapshot is ingested or scored. Research tooling only; no data acquisition, betting, wagering, execution or operational promotion.

## Scope
- Build Python stdlib-only ingestion/validation for a canonical horse-racing pre-off snapshot CSV and conversion of its declared-runner decimal odds into CPE-10 `RacingForecastRecord` market baseline records using CPE-06 de-vigging.
- This increment adds a canonical adapter only. It does not call APIs, scrape sites, acquire real racing data, fit a model, place bets or promote anything. A future licensed provider adapter must map into this canonical CSV and record source provenance/licence.

## Frozen canonical CSV
- UTF-8 CSV with exact header: `race_id,off_time_utc,cutoff_utc,issued_at_utc,race_code,runner,decimal_odds,runner_status`; reject missing/extra columns, blank rows, duplicate exact headers, non-UTF-8 or empty data.
- Each row: non-empty `race_id` and `runner`; times are ISO-8601 UTC (`Z` or `+00:00`, UTC-aware) with `cutoff_utc <= issued_at_utc <= off_time_utc`; `race_code` must be `Flat` for the frozen pilot; `runner_status` in `DECLARED`, `NON_RUNNER`; decimal odds finite real `> 1` for every row; runner names unique within a race; duplicate `(race_id, runner)` rejected.
- All rows of one race must share identical off/cutoff/issued times and race_code. Active declared runners are `DECLARED`; field size of active runners must be between 5 and 16 inclusive. At least one declared runner per race. `lead_minutes = (off_time - cutoff)` must be at least 30 minutes (primary T-30m cutoff or earlier); record exact seconds/minutes deterministically.
- Provenance argument must be a mapping with non-empty `source_id` and `source_version`; all values must be canonical-JSON serialisable. Record `data_digest = sha256(csv_bytes)` and `provenance_digest = cpe.canonical.digest(provenance)`.
- Returned snapshot is immutable dataclasses: `SnapshotRunner(runner, decimal_odds, status)`, `SnapshotRace(race_id, off_time, cutoff, issued_at, race_code, runners, lead_minutes)`, `RacingSnapshot(source_id, source_version, provenance_digest, data_digest, races)`; races sorted by `(off_time, race_id)`, runners sorted by runner name. Invalid input raises `RacingIngestError`.
- `market_baseline_records(snapshot, model_label="market", model_version="devig-v1")`: for each race take only `DECLARED` runners, de-vig their decimal odds proportionally with CPE-06 `devig_market`, and return tuple of CPE-10 `RacingForecastRecord` in snapshot race order with `data_digest=snapshot.data_digest`, `provenance_digest=snapshot.provenance_digest`, same times/cutoff/issued and market label/version. Runner sets/probabilities must be valid and deterministic. No scoring or promotion follows; no network, credentials or raw-data redistribution.
