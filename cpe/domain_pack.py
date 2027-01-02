"""CPE-14 domain packs and prediction envelope (stdlib only). Advisory research contracts only."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from types import MappingProxyType

from .canonical import digest as _digest

PREDICTION_KINDS = ("binary", "multiclass", "ranking", "regression")
_SUM_TOL = 1e-9


class DomainPackError(ValueError):
    pass


class DomainPackConflictError(DomainPackError):
    pass


class PredictionEnvelopeError(DomainPackError):
    pass


def _check_str(err, name, value):
    if not isinstance(value, str) or not value:
        raise err(f"{name} must be a non-empty string")


def _check_utc(name, value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise PredictionEnvelopeError(f"{name} must be a UTC-aware datetime")


def _unique_strings(name, value):
    if isinstance(value, (str, bytes, Mapping)):
        raise DomainPackError(f"{name} must be a non-empty iterable of strings")
    try:
        items = tuple(value)
    except TypeError:
        raise DomainPackError(f"{name} must be a non-empty iterable of strings") from None
    if not items:
        raise DomainPackError(f"{name} must not be empty")
    for item in items:
        _check_str(DomainPackError, f"{name} item", item)
    if len(set(items)) != len(items):
        raise DomainPackError(f"{name} items must be unique")
    return items


def _body_digest(obj):
    return _digest({f.name: getattr(obj, f.name) for f in fields(obj) if f.name != "digest"})


@dataclass(frozen=True)
class DomainPack:
    domain_id: str
    version: str
    title: str
    description: str
    prediction_kind: str
    outcome_fields: tuple
    metrics: tuple
    advisory_only: bool = True
    digest: str = field(init=False)

    def __post_init__(self):
        for name in ("domain_id", "version", "title", "description", "prediction_kind"):
            _check_str(DomainPackError, name, getattr(self, name))
        if self.prediction_kind not in PREDICTION_KINDS:
            raise DomainPackError(f"unknown prediction_kind {self.prediction_kind!r}")
        object.__setattr__(self, "outcome_fields", _unique_strings("outcome_fields", self.outcome_fields))
        object.__setattr__(self, "metrics", _unique_strings("metrics", self.metrics))
        if self.advisory_only is not True:
            raise DomainPackError("advisory_only must be True")
        object.__setattr__(self, "digest", _body_digest(self))


class DomainPackRegistry:
    """Append-only registry keyed by (domain_id, version); never edits or deletes."""

    def __init__(self):
        self._packs = {}
        self._order = []
        self._by_domain = {}

    def register(self, pack):
        if not isinstance(pack, DomainPack):
            raise DomainPackError("pack must be a DomainPack")
        key = (pack.domain_id, pack.version)
        existing = self._packs.get(key)
        if existing is not None:
            if existing.digest == pack.digest:
                return existing
            raise DomainPackConflictError(
                f"{pack.domain_id}@{pack.version} already registered with different content")
        for other in self._by_domain.get(pack.domain_id, ()):
            if other.prediction_kind != pack.prediction_kind or other.advisory_only is not pack.advisory_only:
                raise DomainPackConflictError(
                    f"domain {pack.domain_id!r} prediction_kind/advisory_only is immutable across versions")
        self._packs[key] = pack
        self._order.append(pack)
        self._by_domain.setdefault(pack.domain_id, []).append(pack)
        return pack

    def get(self, domain_id, version):
        try:
            return self._packs[(domain_id, version)]
        except (KeyError, TypeError):
            raise DomainPackError(f"unknown domain pack {domain_id!r}@{version!r}") from None

    def versions(self, domain_id):
        try:
            return tuple(p.version for p in self._by_domain.get(domain_id, ()))
        except TypeError:
            return ()

    def packs(self):
        return tuple(self._order)

    def snapshot(self):
        return {
            f"{p.domain_id}@{p.version}": {
                "prediction_kind": p.prediction_kind,
                "metrics": p.metrics,
                "digest": p.digest,
            }
            for p in self._order
        }


@dataclass(frozen=True)
class PredictionEnvelope:
    prediction_id: str
    domain_id: str
    domain_version: str
    subject_id: str
    event_time: datetime
    cutoff: datetime
    issued_at: datetime
    payload: Mapping
    model_label: str
    model_version: str
    data_digest: str
    provenance_digest: str
    digest: str = field(init=False)

    def __post_init__(self):
        for name in ("prediction_id", "domain_id", "domain_version", "subject_id",
                     "model_label", "model_version", "data_digest", "provenance_digest"):
            _check_str(PredictionEnvelopeError, name, getattr(self, name))
        for name in ("event_time", "cutoff", "issued_at"):
            _check_utc(name, getattr(self, name))
        if not (self.cutoff <= self.issued_at <= self.event_time):
            raise PredictionEnvelopeError("times must satisfy cutoff <= issued_at <= event_time")
        if not isinstance(self.payload, Mapping) or not self.payload:
            raise PredictionEnvelopeError("payload must be a non-empty mapping")
        clean = {}
        for k, v in self.payload.items():
            _check_str(PredictionEnvelopeError, "payload key", k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise PredictionEnvelopeError(f"payload value for {k!r} must be a real number")
            try:
                f = float(v)
            except OverflowError:
                raise PredictionEnvelopeError(f"payload value for {k!r} must be finite") from None
            if not math.isfinite(f):
                raise PredictionEnvelopeError(f"payload value for {k!r} must be finite")
            clean[k] = f
        object.__setattr__(self, "payload", MappingProxyType(clean))
        object.__setattr__(self, "digest", _body_digest(self))


def validate_prediction_for_pack(envelope, pack):
    if not isinstance(envelope, PredictionEnvelope):
        raise DomainPackError("envelope must be a PredictionEnvelope")
    if not isinstance(pack, DomainPack):
        raise DomainPackError("pack must be a DomainPack")
    if envelope.domain_id != pack.domain_id:
        raise DomainPackError("envelope domain_id does not match pack")
    if envelope.domain_version != pack.version:
        raise DomainPackError("envelope domain_version does not match pack")
    kind = pack.prediction_kind
    if kind in ("binary", "multiclass"):
        values = list(envelope.payload.values())
        if kind == "binary" and len(values) != 2:
            raise DomainPackError("binary payload must have exactly 2 probabilities")
        if kind == "multiclass" and len(values) < 2:
            raise DomainPackError("multiclass payload must have at least 2 probabilities")
        if any(v < 0.0 for v in values):
            raise DomainPackError("probabilities must be non-negative")
        if abs(math.fsum(values) - 1.0) > _SUM_TOL:
            raise DomainPackError("probabilities must sum to 1")
    return True
