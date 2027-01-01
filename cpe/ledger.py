"""Pure in-memory, tenant-isolated, append-only ledger."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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


class UnknownReferenceError(LedgerError):
    """Referenced record is absent in the caller's tenant (also covers other tenants)."""


class ConflictError(LedgerError):
    """Same ID with a different digest, or a conflicting revision/outcome."""


class LeakageError(LedgerError):
    """Record would leak information across the forecast's information boundary."""


class MismatchError(LedgerError):
    """Record is inconsistent with the record it references."""


_KINDS = ("pack", "request", "feature", "agent_output", "forecast", "outcome")


def _check(record: Any, cls: type) -> None:
    if not isinstance(record, cls):
        raise TypeError(f"expected {cls.__name__}, got {type(record).__name__}")


class Ledger:
    def __init__(self) -> None:
        self._tables: Dict[str, Dict[Tuple[str, Any], Tuple[str, Any]]] = {k: {} for k in _KINDS}
        self._revisions: Dict[Tuple[str, str], List[str]] = {}
        self._outcome_for_forecast: Dict[Tuple[str, str], str] = {}

    def _existing(self, kind: str, record: Any, key: Any) -> Optional[Any]:
        entry = self._tables[kind].get((record.tenant_id, key))
        if entry is None:
            return None
        if entry[0] == record.digest():
            return entry[1]
        raise ConflictError(f"{kind} {key!r} already exists with a different digest")

    def _store(self, kind: str, record: Any, key: Any) -> Any:
        self._tables[kind][(record.tenant_id, key)] = (record.digest(), record)
        return record

    def _get(self, kind: str, tenant_id: str, key: Any) -> Optional[Any]:
        entry = self._tables[kind].get((tenant_id, key))
        return None if entry is None else entry[1]

    def _require(self, kind: str, tenant_id: str, key: Any) -> Any:
        record = self._get(kind, tenant_id, key)
        if record is None:
            raise UnknownReferenceError(f"{kind} {key!r} not found in tenant")
        return record

    def put_pack(self, pack: DomainPack) -> DomainPack:
        _check(pack, DomainPack)
        key = (pack.pack_id, pack.version)
        existing = self._existing("pack", pack, key)
        return existing if existing is not None else self._store("pack", pack, key)

    def put_request(self, req: PredictionRequest) -> PredictionRequest:
        _check(req, PredictionRequest)
        existing = self._existing("request", req, req.request_id)
        if existing is not None:
            return existing
        pack = self._require("pack", req.tenant_id, (req.pack_id, req.pack_version))
        if (pack.target_type, pack.options, pack.horizon_seconds) != (
            req.target_type,
            req.options,
            req.horizon_seconds,
        ):
            raise MismatchError("request target_type/options/horizon differ from its domain pack")
        return self._store("request", req, req.request_id)

    def put_feature(self, feat: FeatureSnapshot) -> FeatureSnapshot:
        _check(feat, FeatureSnapshot)
        existing = self._existing("feature", feat, feat.feature_id)
        if existing is not None:
            return existing
        req = self._require("request", feat.tenant_id, feat.request_id)
        if feat.available_at > req.observation_cutoff:
            raise LeakageError("feature available_at is after the observation cutoff")
        if feat.available_at > req.issued_at:
            raise LeakageError("feature available_at is after issued_at")
        return self._store("feature", feat, feat.feature_id)

    def put_agent_output(self, out: AgentOutput) -> AgentOutput:
        _check(out, AgentOutput)
        existing = self._existing("agent_output", out, out.output_id)
        if existing is not None:
            return existing
        req = self._require("request", out.tenant_id, out.request_id)
        if {k for k, _ in out.probabilities} != set(req.options):
            raise MismatchError("agent output options differ from the request options")
        return self._store("agent_output", out, out.output_id)

    def put_forecast(self, fc: ForecastSnapshot) -> ForecastSnapshot:
        _check(fc, ForecastSnapshot)
        existing = self._existing("forecast", fc, fc.forecast_id)
        if existing is not None:
            return existing
        req = self._require("request", fc.tenant_id, fc.request_id)
        if (fc.target_type, fc.options, fc.horizon_seconds, fc.issued_at, fc.observation_cutoff) != (
            req.target_type,
            req.options,
            req.horizon_seconds,
            req.issued_at,
            req.observation_cutoff,
        ):
            raise MismatchError("forecast differs from its request")
        ids = self._revisions.setdefault((fc.tenant_id, fc.request_id), [])
        if fc.revision <= len(ids):
            raise ConflictError(f"revision {fc.revision} already exists for request")
        if fc.revision != len(ids) + 1:
            raise ConflictError(f"revision must be {len(ids) + 1}, got {fc.revision}")
        ids.append(fc.forecast_id)
        return self._store("forecast", fc, fc.forecast_id)

    def put_outcome(self, out: OutcomeRecord) -> OutcomeRecord:
        _check(out, OutcomeRecord)
        existing = self._existing("outcome", out, out.outcome_id)
        if existing is not None:
            return existing
        fc = self._require("forecast", out.tenant_id, out.forecast_id)
        if (out.tenant_id, out.forecast_id) in self._outcome_for_forecast:
            raise ConflictError("forecast already has a different outcome")
        if out.known_at <= fc.issued_at:
            raise LeakageError("outcome was already known at or before forecast issued_at")
        if out.resolved_option is not None and out.resolved_option not in fc.options:
            raise MismatchError("resolved_option is not one of the forecast options")
        self._outcome_for_forecast[(out.tenant_id, out.forecast_id)] = out.outcome_id
        return self._store("outcome", out, out.outcome_id)

    def get_pack(self, tenant_id: str, pack_id: str, version: str) -> Optional[DomainPack]:
        return self._get("pack", tenant_id, (pack_id, version))

    def get_request(self, tenant_id: str, request_id: str) -> Optional[PredictionRequest]:
        return self._get("request", tenant_id, request_id)

    def get_feature(self, tenant_id: str, feature_id: str) -> Optional[FeatureSnapshot]:
        return self._get("feature", tenant_id, feature_id)

    def get_forecast(self, tenant_id: str, forecast_id: str) -> Optional[ForecastSnapshot]:
        return self._get("forecast", tenant_id, forecast_id)

    def get_outcome(self, tenant_id: str, outcome_id: str) -> Optional[OutcomeRecord]:
        return self._get("outcome", tenant_id, outcome_id)

    def forecasts_for(self, tenant_id: str, request_id: str) -> Tuple[ForecastSnapshot, ...]:
        ids = self._revisions.get((tenant_id, request_id), [])
        return tuple(self._get("forecast", tenant_id, i) for i in ids)

    def features_for(self, tenant_id: str, request_id: str) -> Tuple[FeatureSnapshot, ...]:
        found = [
            rec
            for (t, _), (_, rec) in self._tables["feature"].items()
            if t == tenant_id and rec.request_id == request_id
        ]
        return tuple(sorted(found, key=lambda f: f.feature_id))
