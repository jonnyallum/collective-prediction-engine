# CPE-00 Audit and CPE-00/01 Design Decisions

## Scaffold audit

- The task instructions describe the repository as an empty scaffold. That description was taken as given.
- The author of this change was told not to read, glob or grep existing files, so no inventory of the repository was made. Nothing here claims what existing files contain, and no existing scaffold file was edited.
- This change adds only `cpe/` (four modules), `tests/test_cpe.py` and this document.
- The tests were written but not executed in the authoring session (no shell was available). Run `pytest tests/test_cpe.py` to verify.
- Any name collision with pre-existing files at these paths was not checked.

## Scope

Offline foundation only: canonical serialisation, validated contracts and an in-memory ledger. Python standard library only (pytest for tests). There are no models, no ingestion, no predictions and no network access.

## Design decisions

### Canonical form (`cpe/canonical.py`)
- Bytes are `json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` encoded as UTF-8. Digest is SHA-256, lowercase hex.
- Dataclasses, enums, tuples, string-keyed mappings and timezone-aware datetimes are converted to JSON primitives first. Datetimes are rendered as UTC `YYYY-MM-DDTHH:MM:SS.ffffffZ`.
- NaN/inf floats, naive datetimes, non-string mapping keys and unsupported types raise.
- An integer and a float of the same value (`1` and `1.0`) serialise differently. Contracts store probabilities as floats so their digests are stable.

### Contracts (`cpe/contracts.py`)
- Frozen dataclasses validate in `__post_init__`. Sequence fields are normalised to tuples and probability maps to sorted `(option, probability)` tuples.
- Timestamps must be timezone-aware with a zero UTC offset. Naive and non-UTC values are rejected.
- `observation_cutoff <= issued_at` on requests and forecasts; `event_time <= available_at` on features.
- Probabilities: at least two options, finite, non-negative, no booleans, sum to 1 within 1e-9.
- Digests must be 64-character lowercase hex. Forecasts carry baseline, model, data and provenance digests, an integer `revision >= 1` and a string `version`.
- Outcome statuses are RESOLVED, UNRESOLVED, CANCELLED and LATE. The spec did not define LATE. Assumption made: RESOLVED and LATE require a winning option, with LATE meaning resolved after the horizon. UNRESOLVED and CANCELLED forbid one. This should be confirmed.
- Feature values are limited to JSON scalars so instances stay immutable.

### Ledger (`cpe/ledger.py`)
- Every ID is globally unique and owned by one tenant. Reusing an ID from another tenant, or reading it with the wrong tenant, raises `TenantIsolationError`.
- Retry of the same ID with the same digest returns the stored object. The same ID with a different digest raises `ConflictError`.
- Forecasts are append-only. Revisions per request must be contiguous from 1. A reused revision under a different ID raises `ConflictError`, and a gap raises `ConsistencyError`.
- Leakage: a feature whose `available_at` exceeds the request's cutoff or `issued_at` is rejected on insert. It is checked again against the forecast's cutoff and `issued_at` when referenced.
- Outcomes are normally known after the forecast, so leakage for outcomes is applied where they could be used as input. A forecast may cite `prior_outcome_ids`, and any cited outcome whose `known_at` exceeds the forecast's cutoff or `issued_at` is rejected as leakage. The spec wording was ambiguous. This is an interpretation and should be confirmed.
- A request has at most one outcome. A second outcome with a different ID or content raises `ConflictError`. A winning option must be one of the request's allowed options.
- A forecast's cutoff must equal its request's cutoff. Its options must equal the request's allowed options.

## Known limitations
- Storage is in memory and not thread-safe. There is no persistence.
- Forecast `issued_at` is not required to increase across revisions.
- Agent outputs are validated and stored but do not yet feed forecasts.
