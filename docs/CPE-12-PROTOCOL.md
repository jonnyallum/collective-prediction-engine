# CPE-12 Append-Only Model Registry and Promotion Boundary Protocol (frozen engineering scope)

Status: frozen 2027-01-02 before any model is registered or promoted. Research tooling only; no trading, orders, market data acquisition, broker credentials, deployment or operational promotion.

## Scope
- Build a Python stdlib-only append-only model registry for prediction/financial research assets: immutable model version registrations plus an event log for lifecycle state, with explicit evidence-bound transitions and no automatic promotion.
- This increment adds registry mechanics only. It does not register a real strategy/model, acquire data, score a model, deploy anything, connect a broker or place orders.
- Registry records are research provenance, not live authority. A status of `APPROVED` in this registry never authorises real-money execution, provider admission or deployment; those remain separate human/operator gates.

## Frozen rules
- `ModelRegistration` fields: non-empty `model_id`, `version`, `domain`, `owner`, `artifact_digest`, `protocol_digest`, `dataset_digest`; UTC-aware `registered_at`; canonical `digest` over all fields except `digest`. Key is `(model_id, version)`. All versions of one `model_id` must share the same non-empty `domain` and `owner` (immutable identity); differing domain/owner raises conflict.
- `ModelLifecycleEvent` fields: `model_id`, `version`, `action` in `REGISTER`, `PROMOTE_SHADOW`, `APPROVE`, `RETIRE`; `from_status` (`NONE` for REGISTER, otherwise a status); `to_status` (`EXPERIMENT` for REGISTER, `SHADOW`, `APPROVED`, `RETIRED`); non-empty `actor`, non-empty `evidence_digest`, UTC-aware `occurred_at`, canonical `digest` over all fields except `digest`.
- Allowed transitions only:
  - REGISTER: unregistered version -> `EXPERIMENT` (requires no prior event for that version).
  - PROMOTE_SHADOW: `EXPERIMENT` -> `SHADOW`.
  - APPROVE: `SHADOW` -> `APPROVED` (explicit approval call only; never inferred from score, trial, PBO, market weight or shadow performance).
  - RETIRE: `EXPERIMENT`, `SHADOW` or `APPROVED` -> `RETIRED`.
  - Any other from/to pair raises `RegistryError`; `RETIRED` is terminal. A version cannot be re-registered or reopened; a replacement requires a new version.
- `ModelRegistry` is append-only and digest-bound: registering/promoting/applying an event requires a matching prior status and non-empty explicit actor/evidence (except registration itself needs `actor`? use one uniform event shape: every event requires non-empty actor and evidence_digest; REGISTER event may use `actor` and `evidence_digest` identifying registration review). Duplicate identical event digest is idempotent; conflicting duplicate for the same `(model_id, version, action)` or duplicate event digest with different content raises `RegistryConflictError`. Events are never edited or deleted.
- Query methods: `status(model_id, version)` returns current status string (`EXPERIMENT`/`SHADOW`/`APPROVED`/`RETIRED`) or raises `RegistryError` if unknown; `history(model_id, version)` returns immutable tuple of events for that version in append order; `registrations()` returns tuple of registrations in append order; `snapshot()` returns deterministic dict keyed by `f"{model_id}@{version}"` with status, registration digest and latest event digest.
- No automatic promotion, no scoring logic, no network, no credentials. Advisory research only; a NO-GO, plain `EXPERIMENT` or `RETIRED` is a valid outcome.
