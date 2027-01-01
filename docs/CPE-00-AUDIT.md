# CPE-00 Scaffold Audit and CPE-00/01 Decisions

## Scaffold audit

- The task forbade reading, globbing or grepping existing files. No existing file was inspected, so **the pre-existing scaffold contents are unaudited and nothing is claimed about them**.
- Only new files were added: `cpe/__init__.py`, `cpe/canonical.py`, `cpe/contracts.py`, `cpe/ledger.py`, `tests/test_cpe.py` and this document. No existing file was edited or deleted. CI, infrastructure, secrets and dependency manifests were not touched.
- Whether `cpe/`, `tests/` or `docs/` already held other files, or whether a pytest config or `conftest.py` exists, was not checked. `tests/test_cpe.py` inserts the repository root into `sys.path` so it does not depend on either.
- The tests were written without a shell, so they have **not been executed** in this change. Run `python -m pytest tests/test_cpe.py` to verify.
- Runtime uses the Python standard library only. Tests use pytest and the standard library. No network access, models, ingestion or predictions are included.

## Decisions

### Canonical form (CPE-00)
- Canonical bytes are `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)` encoded as UTF-8, plus `allow_nan=False` so NaN and infinity raise `ValueError`.
- A digest is the lowercase SHA-256 hex of those bytes. A record digest is taken over `to_dict()`, which includes a `kind` field (the class name) for domain separation.
- Timestamps serialise with `datetime.isoformat()`. Enums serialise as their value. Probabilities serialise as a list of `[option, p]` pairs sorted by option.

### Contracts (CPE-01)
- All contracts are frozen dataclasses that validate in `__post_init__` and raise `ContractError` (a `ValueError`). Mutable inputs are copied into tuples.
- Strings must be non-empty with no surrounding whitespace. Integers must not be `bool`.
- Timestamps must be timezone-aware with a zero UTC offset and are normalised to `timezone.utc`. Naive or non-UTC values are rejected.
- `observation_cutoff <= issued_at`, and `event_time <= available_at` (features) and `observed_at <= known_at` (outcomes).
- Options: at least 2, unique. Probabilities: a mapping with at least 2 entries, finite, non-negative, not `bool`, summing to 1 within `1e-9` using `math.fsum`. For forecasts the keys must equal `options`.
- Forecast digests (`baseline_digest`, `model_digest`, `data_digest`, `provenance_digest`) must be 64 lowercase hex characters.
- Versioning: `DomainPack.version` and `ForecastSnapshot.revision` (integer >= 1) are immutable once recorded.
- Feature values are limited to `None`, `str`, `bool`, `int` or finite `float`, so they stay immutable and hashable.
- Outcome statuses are RESOLVED, UNRESOLVED, CANCELLED and LATE. RESOLVED and LATE require `resolved_option`. UNRESOLVED and CANCELLED require it to be `None`. The task did not define LATE; it is treated here as "resolved after the deadline, option known".

### Ledger (CPE-01)
- In-memory only, with tables keyed by `(tenant_id, id)`. Tenants are isolated, and the same ID may exist in two tenants independently.
- A reference to a record not in the caller's tenant raises `UnknownReferenceError`. The error does not say whether the record exists in another tenant, so it does not reveal cross-tenant existence. Reads for another tenant return `None` or an empty tuple.
- Idempotency: the same ID with the same digest returns the stored record and changes nothing. The same ID with a different digest raises `ConflictError`.
- Forecasts are append-only. Revisions per request must be contiguous from 1. A taken or skipped revision raises `ConflictError`. A forecast must match its request on target_type, options, horizon, `issued_at` and `observation_cutoff`. New information needs a new request.
- Requests must match their registered domain pack (target_type, options, horizon).
- Feature leakage: `available_at` after the request's `observation_cutoff` or `issued_at` raises `LeakageError`. `available_at == observation_cutoff` is allowed.
- Outcome leakage is an interpretation, because the instruction wording ("knowledge after cutoff or issued_at") would reject every real outcome. Here an outcome whose `known_at` is at or before the forecast's `issued_at` is refused as leakage, because the label would already have been known when forecasting. Please confirm or correct this.
- Each forecast accepts at most one outcome. A different outcome for the same forecast raises `ConflictError`. `resolved_option` must be one of the forecast's options.

## Out of scope
Models, data ingestion, prediction generation, persistence, aggregation and scoring.
