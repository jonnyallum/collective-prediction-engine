"""Pure in-memory, append-only, tenant-isolated ledger (stdlib only)."""

from __future__ import annotations

from typing import Any

from .contracts import (
    AgentOutput,
    DomainPack,
    FeatureSnapshot,
    ForecastSnapshot,
    OutcomeRecord,
    PredictionRequest,
)


class LedgerError(Exception):
    """Base class for ledger refusals."""


class TenantIsolationError(LedgerError):
    pass


class ConflictError(LedgerError):
    pass


class LeakageError(LedgerError):
    pass


class UnknownReferenceError(LedgerError):
    pass


class ConsistencyError(LedgerError):
    pass


class Ledger:
    def __init__(self) -> None:
        self._rows: dict = {}
        self._forecasts: dict = {}
        self._outcomes: dict = {}

    def _lookup(self, kind: str, id_: str, obj: Any) -> Any:
        row = self._rows.get((kind, id_))
        if row is None:
            return None
        tenant, stored, stored_digest = row
        if tenant != obj.tenant_id:
            raise TenantIsolationError(f"{kind} {id_!r} belongs to another tenant")
        if stored_digest != obj.digest():
            raise ConflictError(f"{kind} {id_!r} already exists with different content")
        return stored

    def _store(self, kind: str, id_: str, obj: Any) -> Any:
        self._rows[(kind, id_)] = (obj.tenant_id, obj, obj.digest())
        return obj

    def _get(self, kind: str, tenant_id: str, id_: str) -> Any:
        row = self._rows.get((kind, id_))
        if row is None:
            raise UnknownReferenceError(f"unknown {kind} {id_!r}")
        if row[0] != tenant_id:
            raise TenantIsolationError(f"{kind} {id_!r} belongs to another tenant")
        return row[1]

    def get_request(self, tenant_id: str, request_id: str) -> PredictionRequest:
        return self._get("request", tenant_id, request_id)

    def get_forecast(self, tenant_id: str, forecast_id: str) -> ForecastSnapshot:
        return self._get("forecast", tenant_id, forecast_id)

    def get_outcome(self, tenant_id: str, outcome_id: str) -> OutcomeRecord:
        return self._get("outcome", tenant_id, outcome_id)

    def forecasts_for(self, tenant_id: str, request_id: str) -> tuple:
        self._get("request", tenant_id, request_id)
        return tuple(self._forecasts.get(request_id, ()))

    def add_pack(self, pack: DomainPack) -> DomainPack:
        return self._lookup("pack", pack.pack_id, pack) or self._store("pack", pack.pack_id, pack)

    def add_request(self, req: PredictionRequest) -> PredictionRequest:
        existing = self._lookup("request", req.request_id, req)
        if existing:
            return existing
        pack = self._get("pack", req.tenant_id, req.pack_id)
        if (pack.target_type, pack.allowed_options, pack.horizon_seconds) != (
            req.target_type,
            req.allowed_options,
            req.horizon_seconds,
        ):
            raise ConsistencyError("request does not match its domain pack")
        return self._store("request", req.request_id, req)

    def add_feature(self, feat: FeatureSnapshot) -> FeatureSnapshot:
        existing = self._lookup("feature", feat.feature_id, feat)
        if existing:
            return existing
        req = self._get("request", feat.tenant_id, feat.request_id)
        self._check_time("feature", feat.feature_id, feat.available_at, req.observation_cutoff, req.issued_at)
        return self._store("feature", feat.feature_id, feat)

    def add_agent_output(self, out: AgentOutput) -> AgentOutput:
        existing = self._lookup("agent_output", out.output_id, out)
        if existing:
            return existing
        req = self._get("request", out.tenant_id, out.request_id)
        self._check_options(out.probabilities, req)
        return self._store("agent_output", out.output_id, out)

    def add_forecast(self, fc: ForecastSnapshot) -> ForecastSnapshot:
        existing = self._lookup("forecast", fc.forecast_id, fc)
        if existing:
            return existing
        req = self._get("request", fc.tenant_id, fc.request_id)
        if fc.observation_cutoff != req.observation_cutoff:
            raise ConsistencyError("forecast cutoff must equal request cutoff")
        if fc.issued_at < req.issued_at:
            raise ConsistencyError("forecast issued_at precedes request issued_at")
        self._check_options(fc.probabilities, req)
        for fid in fc.feature_ids:
            feat = self._get("feature", fc.tenant_id, fid)
            if feat.request_id != fc.request_id:
                raise ConsistencyError(f"feature {fid!r} belongs to another request")
            self._check_time("feature", fid, feat.available_at, fc.observation_cutoff, fc.issued_at)
        for oid in fc.prior_outcome_ids:
            out = self._get("outcome", fc.tenant_id, oid)
            self._check_time("outcome", oid, out.known_at, fc.observation_cutoff, fc.issued_at)
        history = self._forecasts.setdefault(fc.request_id, [])
        if fc.revision <= len(history):
            raise ConflictError(f"revision {fc.revision} already exists for request {fc.request_id!r}")
        if fc.revision != len(history) + 1:
            raise ConsistencyError("forecast revisions must be contiguous")
        history.append(fc)
        return self._store("forecast", fc.forecast_id, fc)

    def add_outcome(self, out: OutcomeRecord) -> OutcomeRecord:
        existing = self._lookup("outcome", out.outcome_id, out)
        if existing:
            return existing
        req = self._get("request", out.tenant_id, out.request_id)
        if out.winning_option is not None and out.winning_option not in req.allowed_options:
            raise ConsistencyError("winning_option is not an allowed option")
        if out.request_id in self._outcomes:
            raise ConflictError(f"request {out.request_id!r} already has a different outcome")
        self._outcomes[out.request_id] = out.outcome_id
        return self._store("outcome", out.outcome_id, out)

    @staticmethod
    def _check_time(kind: str, id_: str, known_at: Any, cutoff: Any, issued_at: Any) -> None:
        if known_at > cutoff or known_at > issued_at:
            raise LeakageError(f"{kind} {id_!r} became known after the cutoff or issue time")

    @staticmethod
    def _check_options(probabilities: tuple, req: PredictionRequest) -> None:
        if {o for o, _ in probabilities} != set(req.allowed_options):
            raise ConsistencyError("probability options must equal the request's allowed options")
