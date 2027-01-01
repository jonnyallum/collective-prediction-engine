# CPE-00 Scaffold Audit and CPE-00/01 Decisions

## Audit scope
- This change was made without inspecting pre-existing repository files (by instruction), so nothing is claimed about them.
- Added only: `cpe/` (4 modules), `tests/test_cpe.py`, this note. No existing file was edited or deleted.
- Python stdlib only; no network, models, ingestion or predictions.
- The tests were written but not executed in the authoring session.

## Decisions
- Canonical form: JSON with sorted keys, compact separators, `ensure_ascii=False`, UTF-8; SHA-256 hex digest; NaN/Infinity rejected.
- Contracts are frozen dataclasses that validate in `__post_init__`; collections are stored as tuples. Timestamps must be UTC-aware (offset 0); naive values are rejected.
- Probabilities: at least 2 options, finite, non-negative, sum to 1 within 1e-9.
- Digests (baseline, model, data, provenance) are lowercase 64-char SHA-256 hex.
- `revision` and `version` are integers >= 1 and immutable per record.
- `FeatureSnapshot` models one feature observation (`event_time` <= `available_at`).
- Outcome statuses: RESOLVED, UNRESOLVED, CANCELLED, LATE. RESOLVED/LATE require an option; the others forbid one.
- Ledger: in-memory, IDs are globally unique and owned by one tenant; cross-tenant access raises `TenantError`.
- Retrying an identical ID plus digest returns the stored record; differing content raises `ConflictError`.
- Forecast revisions are append-only and contiguous from 1 for a single request.
- Leakage: a feature available after the request cutoff or `issued_at`, or a forecast cutoff later than the request's, raises `LeakageError`.
- Interpretation to confirm: an outcome known at or before the first forecast's `issued_at` is treated as leakage, because outcomes are otherwise necessarily known after issuance.
- One outcome per forecast; a second distinct outcome is a conflict.
