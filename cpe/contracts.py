"""Immutable, validating CPE-01 contracts."""
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from enum import Enum
from math import fsum, isfinite

from .canonical import digest as _digest

PROB_TOL = 1e-9
_HEX = re.compile(r"[0-9a-f]{64}")


class ContractError(ValueError):
    pass


class Status(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"
    LATE = "LATE"


def _str(v, n):
    if not isinstance(v, str) or not v.strip():
        raise ContractError(f"{n} must be a non-empty string")
    return v


def _ts(v, n):
    if not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() != timedelta(0):
        raise ContractError(f"{n} must be a UTC-aware datetime")
    return v


def _dg(v, n):
    if not isinstance(v, str) or not _HEX.fullmatch(v):
        raise ContractError(f"{n} must be a lowercase sha256 hex digest")
    return v


def _rev(v, n):
    if type(v) is not int or v < 1:
        raise ContractError(f"{n} must be an integer >= 1")
    return v


def _hz(v, n):
    if not isinstance(v, timedelta) or v <= timedelta(0):
        raise ContractError(f"{n} must be a positive timedelta")
    return v


def _opts(v, n):
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        raise ContractError(f"{n} must be a collection of strings")
    t = tuple(_str(o, "option") for o in v)
    if len(t) < 2 or len(set(t)) != len(t):
        raise ContractError(f"{n} needs >= 2 unique options")
    return t


def _probs(v, n):
    if not isinstance(v, Mapping) or len(v) < 2:
        raise ContractError(f"{n} needs >= 2 options")
    items = []
    for k, p in v.items():
        _str(k, "option")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not isfinite(p) or p < 0:
            raise ContractError(f"{n}[{k!r}] must be finite and non-negative")
        items.append((k, float(p)))
    if abs(fsum(p for _, p in items) - 1.0) > PROB_TOL:
        raise ContractError(f"{n} must sum to 1 within {PROB_TOL}")
    return tuple(sorted(items))


def _val(v, n):
    if v is not None and not isinstance(v, (str, bool, int, float)):
        raise ContractError(f"{n} must be a JSON scalar")
    if isinstance(v, float) and not isfinite(v):
        raise ContractError(f"{n} must be finite")
    return v


def _status(v, n):
    try:
        return Status(v)
    except ValueError:
        raise ContractError(f"{n} must be one of {[s.value for s in Status]}") from None


def _opt(v, n):
    return None if v is None else _str(v, n)


def _enc(v):
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, timedelta):
        return v.total_seconds()
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, tuple):
        return [_enc(i) for i in v]
    return v


class _Contract:
    def _norm(self, **checks):
        for n, fn in checks.items():
            object.__setattr__(self, n, fn(getattr(self, n), n))

    def to_dict(self):
        d = {f.name: _enc(getattr(self, f.name)) for f in fields(self)}
        d["_type"] = type(self).__name__
        return d

    def digest(self):
        return _digest(self.to_dict())


def _cutoff(o):
    if o.observation_cutoff > o.issued_at:
        raise ContractError("observation_cutoff must not be after issued_at")


@dataclass(frozen=True)
class DomainPack(_Contract):
    tenant_id: str
    pack_id: str
    version: int
    target_type: str
    options: tuple
    horizon: timedelta

    def __post_init__(self):
        self._norm(tenant_id=_str, pack_id=_str, version=_rev, target_type=_str,
                   options=_opts, horizon=_hz)


@dataclass(frozen=True)
class PredictionRequest(_Contract):
    tenant_id: str
    request_id: str
    pack_id: str
    pack_version: int
    target_type: str
    options: tuple
    horizon: timedelta
    issued_at: datetime
    observation_cutoff: datetime

    def __post_init__(self):
        self._norm(tenant_id=_str, request_id=_str, pack_id=_str, pack_version=_rev,
                   target_type=_str, options=_opts, horizon=_hz, issued_at=_ts,
                   observation_cutoff=_ts)
        _cutoff(self)


@dataclass(frozen=True)
class FeatureSnapshot(_Contract):
    tenant_id: str
    feature_id: str
    request_id: str
    name: str
    value: object
    event_time: datetime
    available_at: datetime

    def __post_init__(self):
        self._norm(tenant_id=_str, feature_id=_str, request_id=_str, name=_str,
                   value=_val, event_time=_ts, available_at=_ts)
        if self.event_time > self.available_at:
            raise ContractError("event_time must not be after available_at")


@dataclass(frozen=True)
class AgentOutput(_Contract):
    tenant_id: str
    output_id: str
    request_id: str
    agent_id: str
    probabilities: object
    provenance_digest: str

    def __post_init__(self):
        self._norm(tenant_id=_str, output_id=_str, request_id=_str, agent_id=_str,
                   probabilities=_probs, provenance_digest=_dg)


@dataclass(frozen=True)
class ForecastSnapshot(_Contract):
    tenant_id: str
    forecast_id: str
    request_id: str
    revision: int
    issued_at: datetime
    observation_cutoff: datetime
    probabilities: object
    baseline_digest: str
    model_digest: str
    data_digest: str
    provenance_digest: str

    def __post_init__(self):
        self._norm(tenant_id=_str, forecast_id=_str, request_id=_str, revision=_rev,
                   issued_at=_ts, observation_cutoff=_ts, probabilities=_probs,
                   baseline_digest=_dg, model_digest=_dg, data_digest=_dg,
                   provenance_digest=_dg)
        _cutoff(self)

    @property
    def options(self):
        return tuple(k for k, _ in self.probabilities)


@dataclass(frozen=True)
class OutcomeRecord(_Contract):
    tenant_id: str
    outcome_id: str
    forecast_id: str
    status: Status
    known_at: datetime
    option: object = None

    def __post_init__(self):
        self._norm(tenant_id=_str, outcome_id=_str, forecast_id=_str, status=_status,
                   known_at=_ts, option=_opt)
        needs = self.status in (Status.RESOLVED, Status.LATE)
        if needs != (self.option is not None):
            raise ContractError("option is required for RESOLVED/LATE and forbidden otherwise")
