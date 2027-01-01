"""Immutable, validating CPE contracts. All timestamps must be UTC-aware."""
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from types import MappingProxyType

from .canonical import digest as _digest

_HEX = re.compile(r"[0-9a-f]{64}")
_EPS = 1e-9


class ContractError(ValueError):
    pass


class OutcomeStatus(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"
    LATE = "LATE"


def _req(ok, msg):
    if not ok:
        raise ContractError(msg)


def _pos(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def freeze(v):
    if isinstance(v, Mapping):
        return MappingProxyType({k: freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(freeze(x) for x in v)
    return v


def _options(v):
    _req(isinstance(v, (list, tuple)), "options must be a sequence")
    _req(
        len(v) >= 2 and len(set(v)) == len(v)
        and all(isinstance(o, str) and o.strip() for o in v),
        "options need >=2 unique non-empty strings",
    )
    return tuple(v)


def _horizon(v):
    _req(isinstance(v, timedelta) and v > timedelta(0), "horizon must be a positive timedelta")
    return v


def _probs(p, options=None):
    _req(isinstance(p, Mapping), "probabilities must be a mapping")
    _req(len(p) >= 2, "probabilities need >=2 options")
    _req(all(isinstance(k, str) and k for k in p), "probability keys must be non-empty strings")
    if options is not None:
        _req(set(p) == set(options), "probabilities must cover exactly the options")
    for k, v in p.items():
        _req(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and v >= 0,
            f"invalid probability for {k!r}",
        )
    _req(abs(math.fsum(p.values()) - 1.0) <= _EPS, "probabilities must sum to 1")
    return MappingProxyType({k: float(v) for k, v in p.items()})


class _Rec:
    _strs = _times = _digs = ()

    def __post_init__(self):
        for n in self._strs:
            v = getattr(self, n)
            _req(isinstance(v, str) and v.strip() != "", f"{n} must be a non-empty string")
        for n in self._times:
            v = getattr(self, n)
            _req(isinstance(v, datetime) and v.utcoffset() == timedelta(0),
                 f"{n} must be a UTC-aware datetime")
        for n in self._digs:
            v = getattr(self, n)
            _req(isinstance(v, str) and _HEX.fullmatch(v), f"{n} must be a lowercase sha256 hex digest")
        self._check()
        try:
            _digest(self)
        except (TypeError, ValueError) as e:
            raise ContractError(f"not canonicalizable: {e}") from e

    def _set(self, name, value):
        object.__setattr__(self, name, value)

    def _check(self):
        pass

    @property
    def digest(self):
        return _digest(self)


@dataclass(frozen=True)
class DomainPack(_Rec):
    tenant_id: str
    pack_id: str
    version: int
    target_type: str
    options: tuple
    horizon: timedelta
    _strs = ("tenant_id", "pack_id", "target_type")

    def _check(self):
        _req(_pos(self.version), "version must be an int >= 1")
        self._set("options", _options(self.options))
        _horizon(self.horizon)


@dataclass(frozen=True)
class PredictionRequest(_Rec):
    tenant_id: str
    request_id: str
    pack_id: str
    pack_version: int
    target_type: str
    options: tuple
    horizon: timedelta
    issued_at: datetime
    observation_cutoff: datetime
    _strs = ("tenant_id", "request_id", "pack_id", "target_type")
    _times = ("issued_at", "observation_cutoff")

    def _check(self):
        _req(_pos(self.pack_version), "pack_version must be an int >= 1")
        self._set("options", _options(self.options))
        _horizon(self.horizon)
        _req(self.observation_cutoff <= self.issued_at, "observation_cutoff must not be after issued_at")


@dataclass(frozen=True)
class FeatureSnapshot(_Rec):
    tenant_id: str
    feature_id: str
    request_id: str
    name: str
    value: object
    event_time: datetime
    available_at: datetime
    _strs = ("tenant_id", "feature_id", "request_id", "name")
    _times = ("event_time", "available_at")

    def _check(self):
        self._set("value", freeze(self.value))
        _req(self.event_time <= self.available_at, "available_at must not precede event_time")


@dataclass(frozen=True)
class AgentOutput(_Rec):
    tenant_id: str
    output_id: str
    request_id: str
    agent_id: str
    probabilities: Mapping
    issued_at: datetime
    provenance_digest: str
    _strs = ("tenant_id", "output_id", "request_id", "agent_id")
    _times = ("issued_at",)
    _digs = ("provenance_digest",)

    def _check(self):
        self._set("probabilities", _probs(self.probabilities))


@dataclass(frozen=True)
class ForecastSnapshot(_Rec):
    tenant_id: str
    forecast_id: str
    request_id: str
    revision: int
    pack_id: str
    pack_version: int
    target_type: str
    options: tuple
    horizon: timedelta
    probabilities: Mapping
    issued_at: datetime
    observation_cutoff: datetime
    baseline_digest: str
    model_digest: str
    data_digest: str
    provenance_digest: str
    _strs = ("tenant_id", "forecast_id", "request_id", "pack_id", "target_type")
    _times = ("issued_at", "observation_cutoff")
    _digs = ("baseline_digest", "model_digest", "data_digest", "provenance_digest")

    def _check(self):
        _req(_pos(self.revision), "revision must be an int >= 1")
        _req(_pos(self.pack_version), "pack_version must be an int >= 1")
        self._set("options", _options(self.options))
        _horizon(self.horizon)
        self._set("probabilities", _probs(self.probabilities, self.options))
        _req(self.observation_cutoff <= self.issued_at, "observation_cutoff must not be after issued_at")


@dataclass(frozen=True)
class OutcomeRecord(_Rec):
    tenant_id: str
    outcome_id: str
    request_id: str
    status: OutcomeStatus
    resolved_option: object
    knowledge_time: datetime
    _strs = ("tenant_id", "outcome_id", "request_id")
    _times = ("knowledge_time",)

    def _check(self):
        try:
            st = OutcomeStatus(self.status)
        except ValueError:
            raise ContractError(f"unknown outcome status {self.status!r}") from None
        self._set("status", st)
        has = st in (OutcomeStatus.RESOLVED, OutcomeStatus.LATE)
        _req(has == (self.resolved_option is not None),
             "resolved_option is required for RESOLVED/LATE and forbidden otherwise")
        _req(not has or (isinstance(self.resolved_option, str) and self.resolved_option),
             "resolved_option must be a non-empty string")
