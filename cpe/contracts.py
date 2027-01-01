"""Strict, immutable, self-validating contracts (stdlib only)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from .canonical import canonical_bytes, sha256_digest


class ContractError(ValueError):
    """Raised when a contract object violates validation or consistency rules."""


class OutcomeStatus(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"
    LATE = "LATE"


_HEX = frozenset("0123456789abcdef")
_set = object.__setattr__


def _text(name: str, v: Any) -> str:
    if not isinstance(v, str) or not v or v != v.strip():
        raise ContractError(f"{name} must be a non-empty, trimmed string")
    return v


def _digest(name: str, v: Any) -> str:
    if not isinstance(v, str) or len(v) != 64 or not set(v) <= _HEX:
        raise ContractError(f"{name} must be a 64-char lowercase hex SHA-256 digest")
    return v


def _utc(name: str, v: Any) -> datetime:
    if not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() != timedelta(0):
        raise ContractError(f"{name} must be a timezone-aware UTC datetime")
    return v


def _pos_int(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ContractError(f"{name} must be an integer >= 1")
    return v


def _texts(name: str, v: Any, minimum: int = 0) -> tuple:
    if isinstance(v, (str, bytes)) or not isinstance(v, (tuple, list)):
        raise ContractError(f"{name} must be a tuple or list of strings")
    out = tuple(_text(name, o) for o in v)
    if len(set(out)) != len(out):
        raise ContractError(f"{name} must not contain duplicates")
    if len(out) < minimum:
        raise ContractError(f"{name} must contain at least {minimum} entries")
    return out


def _dist(name: str, v: Any) -> tuple:
    items = v.items() if isinstance(v, Mapping) else v
    try:
        pairs = [(o, p) for o, p in items]
    except (TypeError, ValueError):
        raise ContractError(f"{name} must be a mapping or sequence of (option, probability)")
    if len(pairs) < 2:
        raise ContractError(f"{name} needs at least two options")
    seen = set()
    for option, p in pairs:
        _text(f"{name} option", option)
        if option in seen:
            raise ContractError(f"{name} has duplicate option {option!r}")
        seen.add(option)
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0:
            raise ContractError(f"{name} probabilities must be finite and non-negative")
    if abs(math.fsum(p for _, p in pairs) - 1.0) > 1e-9:
        raise ContractError(f"{name} probabilities must sum to 1")
    return tuple(sorted((o, float(p)) for o, p in pairs))


class _Contract:
    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True)
class DomainPack(_Contract):
    pack_id: str
    tenant_id: str
    version: str
    target_type: str
    allowed_options: tuple
    horizon_seconds: int
    baseline_digest: str

    def __post_init__(self) -> None:
        for n in ("pack_id", "tenant_id", "version", "target_type"):
            _text(n, getattr(self, n))
        _set(self, "allowed_options", _texts("allowed_options", self.allowed_options, 2))
        _pos_int("horizon_seconds", self.horizon_seconds)
        _digest("baseline_digest", self.baseline_digest)


@dataclass(frozen=True)
class PredictionRequest(_Contract):
    request_id: str
    tenant_id: str
    pack_id: str
    target_type: str
    allowed_options: tuple
    horizon_seconds: int
    issued_at: datetime
    observation_cutoff: datetime

    def __post_init__(self) -> None:
        for n in ("request_id", "tenant_id", "pack_id", "target_type"):
            _text(n, getattr(self, n))
        _set(self, "allowed_options", _texts("allowed_options", self.allowed_options, 2))
        _pos_int("horizon_seconds", self.horizon_seconds)
        _utc("issued_at", self.issued_at)
        _utc("observation_cutoff", self.observation_cutoff)
        if self.observation_cutoff > self.issued_at:
            raise ContractError("observation_cutoff must not be after issued_at")


@dataclass(frozen=True)
class FeatureSnapshot(_Contract):
    feature_id: str
    tenant_id: str
    request_id: str
    name: str
    value: Any
    event_time: datetime
    available_at: datetime

    def __post_init__(self) -> None:
        for n in ("feature_id", "tenant_id", "request_id", "name"):
            _text(n, getattr(self, n))
        if self.value is not None and not isinstance(self.value, (bool, int, float, str)):
            raise ContractError("feature value must be a JSON scalar")
        try:
            canonical_bytes(self.value)
        except ValueError:
            raise ContractError("feature value must be finite")
        _utc("event_time", self.event_time)
        _utc("available_at", self.available_at)
        if self.event_time > self.available_at:
            raise ContractError("event_time must not be after available_at")


@dataclass(frozen=True)
class AgentOutput(_Contract):
    output_id: str
    tenant_id: str
    request_id: str
    agent_id: str
    produced_at: datetime
    probabilities: Any
    model_digest: str
    provenance_digest: str

    def __post_init__(self) -> None:
        for n in ("output_id", "tenant_id", "request_id", "agent_id"):
            _text(n, getattr(self, n))
        _utc("produced_at", self.produced_at)
        _set(self, "probabilities", _dist("probabilities", self.probabilities))
        _digest("model_digest", self.model_digest)
        _digest("provenance_digest", self.provenance_digest)


@dataclass(frozen=True)
class ForecastSnapshot(_Contract):
    forecast_id: str
    tenant_id: str
    request_id: str
    revision: int
    version: str
    issued_at: datetime
    observation_cutoff: datetime
    probabilities: Any
    baseline_digest: str
    model_digest: str
    data_digest: str
    provenance_digest: str
    feature_ids: tuple = ()
    prior_outcome_ids: tuple = ()

    def __post_init__(self) -> None:
        for n in ("forecast_id", "tenant_id", "request_id", "version"):
            _text(n, getattr(self, n))
        _pos_int("revision", self.revision)
        _utc("issued_at", self.issued_at)
        _utc("observation_cutoff", self.observation_cutoff)
        if self.observation_cutoff > self.issued_at:
            raise ContractError("observation_cutoff must not be after issued_at")
        _set(self, "probabilities", _dist("probabilities", self.probabilities))
        for n in ("baseline_digest", "model_digest", "data_digest", "provenance_digest"):
            _digest(n, getattr(self, n))
        _set(self, "feature_ids", _texts("feature_ids", self.feature_ids))
        _set(self, "prior_outcome_ids", _texts("prior_outcome_ids", self.prior_outcome_ids))


@dataclass(frozen=True)
class OutcomeRecord(_Contract):
    outcome_id: str
    tenant_id: str
    request_id: str
    status: OutcomeStatus
    known_at: datetime
    winning_option: Any = None

    def __post_init__(self) -> None:
        for n in ("outcome_id", "tenant_id", "request_id"):
            _text(n, getattr(self, n))
        try:
            _set(self, "status", OutcomeStatus(self.status))
        except ValueError:
            raise ContractError(f"unknown outcome status {self.status!r}")
        _utc("known_at", self.known_at)
        has_winner = self.winning_option is not None
        if has_winner:
            _text("winning_option", self.winning_option)
        needs_winner = self.status in (OutcomeStatus.RESOLVED, OutcomeStatus.LATE)
        if needs_winner != has_winner:
            raise ContractError(
                f"status {self.status.value} {'requires' if needs_winner else 'forbids'} winning_option"
            )
