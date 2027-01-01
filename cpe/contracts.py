"""Strict, immutable contracts. Every constructor validates and raises ContractError."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional, Tuple

from .canonical import sha256_hex

PROB_TOLERANCE = 1e-9
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when a contract object fails validation."""


class OutcomeStatus(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"
    LATE = "LATE"


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _text(name: str, v: Any) -> str:
    if not isinstance(v, str) or not v or v != v.strip():
        raise ContractError(f"{name} must be a non-empty string without surrounding whitespace")
    return v


def _int(name: str, v: Any, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise ContractError(f"{name} must be an integer >= {minimum}")
    return v


def _utc(name: str, v: Any) -> datetime:
    if not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() is None:
        raise ContractError(f"{name} must be a timezone-aware datetime")
    if v.utcoffset() != timedelta(0):
        raise ContractError(f"{name} must be in UTC")
    return v.astimezone(timezone.utc)


def _digest(name: str, v: Any) -> str:
    if not isinstance(v, str) or not _DIGEST_RE.match(v):
        raise ContractError(f"{name} must be a lowercase hex SHA-256 digest")
    return v


def _options(name: str, v: Any) -> Tuple[str, ...]:
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        raise ContractError(f"{name} must be a list/tuple of at least 2 options")
    for o in v:
        _text(f"{name} entry", o)
    if len(set(v)) != len(v):
        raise ContractError(f"{name} must not contain duplicates")
    return tuple(v)


def _probs(name: str, v: Any, options: Optional[Tuple[str, ...]] = None) -> Tuple[Tuple[str, float], ...]:
    if isinstance(v, tuple):
        try:
            d = dict(v)
        except (TypeError, ValueError):
            raise ContractError(f"{name} is not a valid mapping") from None
        if len(d) != len(v):
            raise ContractError(f"{name} has duplicate options")
        v = d
    if not isinstance(v, Mapping) or len(v) < 2:
        raise ContractError(f"{name} must be a mapping with at least 2 options")
    items = []
    for k, x in v.items():
        _text(f"{name} option", k)
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ContractError(f"{name}[{k!r}] must be a number")
        try:
            f = float(x)
        except OverflowError:
            raise ContractError(f"{name}[{k!r}] is out of range") from None
        if not math.isfinite(f) or f < 0.0:
            raise ContractError(f"{name}[{k!r}] must be finite and non-negative")
        items.append((k, f))
    if abs(math.fsum(p for _, p in items) - 1.0) > PROB_TOLERANCE:
        raise ContractError(f"{name} must sum to 1 within {PROB_TOLERANCE}")
    if options is not None and {k for k, _ in items} != set(options):
        raise ContractError(f"{name} keys must equal the option set")
    return tuple(sorted(items))


def _jsonable(v: Any) -> Any:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    return v


class _Record:
    def to_dict(self) -> dict:
        d = {f.name: _jsonable(getattr(self, f.name)) for f in fields(self)}  # type: ignore[arg-type]
        d["kind"] = type(self).__name__
        return d

    def digest(self) -> str:
        return sha256_hex(self.to_dict())


@dataclass(frozen=True)
class DomainPack(_Record):
    tenant_id: str
    pack_id: str
    version: str
    target_type: str
    options: Tuple[str, ...]
    horizon_seconds: int

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("pack_id", self.pack_id)
        _text("version", self.version)
        _text("target_type", self.target_type)
        _set(self, "options", _options("options", self.options))
        _int("horizon_seconds", self.horizon_seconds, 1)


@dataclass(frozen=True)
class PredictionRequest(_Record):
    tenant_id: str
    request_id: str
    pack_id: str
    pack_version: str
    target_type: str
    options: Tuple[str, ...]
    horizon_seconds: int
    issued_at: datetime
    observation_cutoff: datetime

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("request_id", self.request_id)
        _text("pack_id", self.pack_id)
        _text("pack_version", self.pack_version)
        _text("target_type", self.target_type)
        _set(self, "options", _options("options", self.options))
        _int("horizon_seconds", self.horizon_seconds, 1)
        _set(self, "issued_at", _utc("issued_at", self.issued_at))
        _set(self, "observation_cutoff", _utc("observation_cutoff", self.observation_cutoff))
        if self.observation_cutoff > self.issued_at:
            raise ContractError("observation_cutoff must not be after issued_at")


@dataclass(frozen=True)
class FeatureSnapshot(_Record):
    tenant_id: str
    feature_id: str
    request_id: str
    name: str
    value: Any
    event_time: datetime
    available_at: datetime

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("feature_id", self.feature_id)
        _text("request_id", self.request_id)
        _text("name", self.name)
        v = self.value
        if v is not None and (not isinstance(v, (str, int, float, bool)) or (isinstance(v, float) and not math.isfinite(v))):
            raise ContractError("value must be None, str, bool, int or a finite float")
        _set(self, "event_time", _utc("event_time", self.event_time))
        _set(self, "available_at", _utc("available_at", self.available_at))
        if self.event_time > self.available_at:
            raise ContractError("event_time must not be after available_at")


@dataclass(frozen=True)
class AgentOutput(_Record):
    tenant_id: str
    output_id: str
    request_id: str
    agent_id: str
    probabilities: Tuple[Tuple[str, float], ...]
    model_digest: str
    created_at: datetime

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("output_id", self.output_id)
        _text("request_id", self.request_id)
        _text("agent_id", self.agent_id)
        _set(self, "probabilities", _probs("probabilities", self.probabilities))
        _digest("model_digest", self.model_digest)
        _set(self, "created_at", _utc("created_at", self.created_at))


@dataclass(frozen=True)
class ForecastSnapshot(_Record):
    tenant_id: str
    forecast_id: str
    request_id: str
    revision: int
    target_type: str
    options: Tuple[str, ...]
    horizon_seconds: int
    issued_at: datetime
    observation_cutoff: datetime
    probabilities: Tuple[Tuple[str, float], ...]
    baseline_digest: str
    model_digest: str
    data_digest: str
    provenance_digest: str

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("forecast_id", self.forecast_id)
        _text("request_id", self.request_id)
        _int("revision", self.revision, 1)
        _text("target_type", self.target_type)
        _set(self, "options", _options("options", self.options))
        _int("horizon_seconds", self.horizon_seconds, 1)
        _set(self, "issued_at", _utc("issued_at", self.issued_at))
        _set(self, "observation_cutoff", _utc("observation_cutoff", self.observation_cutoff))
        if self.observation_cutoff > self.issued_at:
            raise ContractError("observation_cutoff must not be after issued_at")
        _set(self, "probabilities", _probs("probabilities", self.probabilities, self.options))
        _digest("baseline_digest", self.baseline_digest)
        _digest("model_digest", self.model_digest)
        _digest("data_digest", self.data_digest)
        _digest("provenance_digest", self.provenance_digest)


@dataclass(frozen=True)
class OutcomeRecord(_Record):
    tenant_id: str
    outcome_id: str
    forecast_id: str
    status: OutcomeStatus
    resolved_option: Optional[str]
    observed_at: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        _text("tenant_id", self.tenant_id)
        _text("outcome_id", self.outcome_id)
        _text("forecast_id", self.forecast_id)
        if not isinstance(self.status, str):
            raise ContractError("status must be an OutcomeStatus or its string value")
        try:
            _set(self, "status", OutcomeStatus(self.status))
        except ValueError:
            raise ContractError(f"unknown status {self.status!r}") from None
        if self.status in (OutcomeStatus.RESOLVED, OutcomeStatus.LATE):
            _text("resolved_option", self.resolved_option)
        elif self.resolved_option is not None:
            raise ContractError(f"resolved_option must be None for {self.status.value}")
        _set(self, "observed_at", _utc("observed_at", self.observed_at))
        _set(self, "known_at", _utc("known_at", self.known_at))
        if self.observed_at > self.known_at:
            raise ContractError("observed_at must not be after known_at")
