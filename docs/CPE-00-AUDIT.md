# CPE-00/01 Scaffold Audit and Decisions

## Audit scope
- This change added new files only (`cpe/`, `tests/test_cpe.py`, this doc). Existing repository files were not read or edited, so nothing is claimed about them.
- Stdlib only. No network, models, ingestion or prediction logic.
- The tests were written without being run in the authoring environment. Run `python -m pytest tests/test_cpe.py` to verify.

## Decisions
- Canonical form: `json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False)` as UTF-8. NaN/inf raise `ValueError`. Digest is SHA-256 hex.
- Datetimes serialise as UTC ISO-8601 with `Z`; `timedelta` horizons serialise as seconds.
- Contracts are frozen dataclasses. Mappings and sequences are copied into read-only forms. Naive or non-UTC-offset timestamps are rejected with `ContractError`.
- Probabilities: at least 2 options, finite, non-negative, summing to 1 within 1e-9; forecast keys must equal its options.
- `version` (pack) and `revision` (forecast) are positive ints and immutable on the frozen records.
- Ledger record IDs are globally unique. An ID or reference owned by another tenant raises `TenantError`.
- A retry with the same ID and digest returns the stored record. The same ID with a different digest raises `ConflictError`.
- Forecasts are append-only. Revisions must be sequential from 1 per request and must match the request's pack, options, horizon and cutoff.
- Feature leakage: `available_at` after the request's `observation_cutoff` or `issued_at` is rejected.
- Outcome leakage (interpretation): an outcome's `knowledge_time` must be strictly after the request's `issued_at`/`observation_cutoff` and every forecast's `issued_at`. Forecasts issued at or after a known outcome are rejected. One outcome per request.
- Outcome statuses: RESOLVED, UNRESOLVED, CANCELLED, LATE. `resolved_option` is required for RESOLVED/LATE and forbidden otherwise.
- `AgentOutput` is validated as a contract but is not yet stored by the ledger.
