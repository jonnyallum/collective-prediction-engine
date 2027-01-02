"""CPE-12 append-only model registry (stdlib only). Research provenance, not deployment authority."""
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta

from .canonical import digest as _digest

ACTIONS = ("REGISTER", "PROMOTE_SHADOW", "APPROVE", "RETIRE")
STATUSES = ("NONE", "EXPERIMENT", "SHADOW", "APPROVED", "RETIRED")

# action -> (allowed from statuses, to status)
_TRANSITIONS = {
    "REGISTER": (("NONE",), "EXPERIMENT"),
    "PROMOTE_SHADOW": (("EXPERIMENT",), "SHADOW"),
    "APPROVE": (("SHADOW",), "APPROVED"),
    "RETIRE": (("EXPERIMENT", "SHADOW", "APPROVED"), "RETIRED"),
}


class RegistryError(ValueError):
    pass


class RegistryConflictError(RegistryError):
    pass


def _check_str(name, value):
    if not isinstance(value, str) or not value:
        raise RegistryError(f"{name} must be a non-empty string")


def _check_utc(name, value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise RegistryError(f"{name} must be a UTC-aware datetime")


def _body_digest(obj):
    return _digest({f.name: getattr(obj, f.name) for f in fields(obj) if f.name != "digest"})


@dataclass(frozen=True)
class ModelRegistration:
    model_id: str
    version: str
    domain: str
    owner: str
    artifact_digest: str
    protocol_digest: str
    dataset_digest: str
    registered_at: datetime
    digest: str = field(init=False)

    def __post_init__(self):
        for name in ("model_id", "version", "domain", "owner",
                     "artifact_digest", "protocol_digest", "dataset_digest"):
            _check_str(name, getattr(self, name))
        _check_utc("registered_at", self.registered_at)
        object.__setattr__(self, "digest", _body_digest(self))


@dataclass(frozen=True)
class ModelLifecycleEvent:
    model_id: str
    version: str
    action: str
    from_status: str
    to_status: str
    actor: str
    evidence_digest: str
    occurred_at: datetime
    digest: str = field(init=False)

    def __post_init__(self):
        for name in ("model_id", "version", "action", "from_status", "to_status",
                     "actor", "evidence_digest"):
            _check_str(name, getattr(self, name))
        if self.action not in ACTIONS:
            raise RegistryError(f"unknown action {self.action!r}")
        if self.from_status not in STATUSES:
            raise RegistryError(f"unknown from_status {self.from_status!r}")
        if self.to_status not in STATUSES:
            raise RegistryError(f"unknown to_status {self.to_status!r}")
        _check_utc("occurred_at", self.occurred_at)
        object.__setattr__(self, "digest", _body_digest(self))


class ModelRegistry:
    """Append-only registry; transitions are explicit, evidence-bound, never automatic."""

    def __init__(self):
        self._registrations = {}
        self._reg_order = []
        self._events = {}
        self._identity = {}

    def _require(self, model_id, version):
        key = (model_id, version)
        try:
            return key, self._events[key]
        except (KeyError, TypeError):
            raise RegistryError(f"unknown model version {model_id!r}@{version!r}") from None

    def register(self, registration, actor, evidence_digest, occurred_at=None):
        if not isinstance(registration, ModelRegistration):
            raise RegistryError("registration must be a ModelRegistration")
        key = (registration.model_id, registration.version)
        existing = self._registrations.get(key)
        if existing is not None:
            if existing.digest == registration.digest:
                return self._events[key][0]
            raise RegistryConflictError(
                f"{registration.model_id}@{registration.version} already registered with different content")
        identity = self._identity.get(registration.model_id)
        if identity is not None and identity != (registration.domain, registration.owner):
            raise RegistryConflictError(
                f"model_id {registration.model_id!r} domain/owner is immutable across versions")
        event = ModelLifecycleEvent(
            registration.model_id, registration.version, "REGISTER", "NONE", "EXPERIMENT",
            actor, evidence_digest,
            registration.registered_at if occurred_at is None else occurred_at)
        self._registrations[key] = registration
        self._reg_order.append(registration)
        self._identity.setdefault(registration.model_id, (registration.domain, registration.owner))
        self._events[key] = [event]
        return event

    def _apply(self, action, model_id, version, actor, evidence_digest, occurred_at):
        key, events = self._require(model_id, version)
        allowed_from, to_status = _TRANSITIONS[action]
        prior = next((e for e in events if e.action == action), None)
        if prior is not None:
            candidate = ModelLifecycleEvent(
                model_id, version, action, prior.from_status, to_status,
                actor, evidence_digest, occurred_at)
            if candidate.digest == prior.digest:
                return prior
            raise RegistryConflictError(
                f"{model_id}@{version} already has a different {action} event")
        current = events[-1].to_status
        if current not in allowed_from:
            raise RegistryError(f"{action} not allowed from status {current}")
        event = ModelLifecycleEvent(
            model_id, version, action, current, to_status, actor, evidence_digest, occurred_at)
        events.append(event)
        return event

    def promote_shadow(self, model_id, version, actor, evidence_digest, occurred_at):
        return self._apply("PROMOTE_SHADOW", model_id, version, actor, evidence_digest, occurred_at)

    def approve(self, model_id, version, actor, evidence_digest, occurred_at):
        return self._apply("APPROVE", model_id, version, actor, evidence_digest, occurred_at)

    def retire(self, model_id, version, actor, evidence_digest, occurred_at):
        return self._apply("RETIRE", model_id, version, actor, evidence_digest, occurred_at)

    def status(self, model_id, version):
        return self._require(model_id, version)[1][-1].to_status

    def history(self, model_id, version):
        return tuple(self._require(model_id, version)[1])

    def registrations(self):
        return tuple(self._reg_order)

    def snapshot(self):
        return {
            f"{r.model_id}@{r.version}": {
                "status": self._events[(r.model_id, r.version)][-1].to_status,
                "registration_digest": r.digest,
                "latest_event_digest": self._events[(r.model_id, r.version)][-1].digest,
            }
            for r in self._reg_order
        }
