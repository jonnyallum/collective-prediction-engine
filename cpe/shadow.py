"""CPE-05 immutable shadow forecast ledger with outcome reconciliation (stdlib only)."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from enum import Enum
from numbers import Real
from types import MappingProxyType

from .canonical import digest
from .football import RESULTS, Fixture, result_from_goals
from .metrics import MetricError, evaluate, validate_probabilities


class ShadowError(ValueError):
    pass


class ShadowConflictError(ShadowError):
    pass


class ShadowStatus(str, Enum):
    RESOLVED = "RESOLVED"
    LATE = "LATE"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"


SCORED = (ShadowStatus.RESOLVED, ShadowStatus.LATE)


def _utc(v):
    return isinstance(v, datetime) and v.utcoffset() == timedelta(0)


def _text(name, v):
    if not isinstance(v, str) or not v.strip():
        raise ShadowError(f"{name} must be a non-empty string")


def _set(obj, **kw):
    for k, v in kw.items():
        object.__setattr__(obj, k, v)


def _seal(obj):
    _set(obj, digest=digest({f.name: getattr(obj, f.name) for f in fields(obj)
                             if f.name != "digest"}))


def _probs(name, p):
    try:
        return MappingProxyType(dict(zip(RESULTS, validate_probabilities(p, RESULTS))))
    except MetricError as e:
        raise ShadowError(f"{name}: {e}") from None


def _weights(w):
    if not isinstance(w, Mapping) or not w:
        raise ShadowError("weights must be a non-empty mapping")
    for k, v in w.items():
        _text("weight label", k)
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0:
            raise ShadowError(f"invalid weight for {k!r}")
    if abs(math.fsum(w.values()) - 1.0) > 1e-9:
        raise ShadowError("weights must sum to 1")
    return MappingProxyType({k: float(v) for k, v in w.items()})


@dataclass(frozen=True)
class UpcomingFixture:
    fixture_id: str
    kickoff: datetime
    home_team: str
    away_team: str

    def __post_init__(self):
        for n in ("fixture_id", "home_team", "away_team"):
            _text(n, getattr(self, n))
        if self.home_team == self.away_team:
            raise ShadowError("home_team and away_team must differ")
        if not _utc(self.kickoff):
            raise ShadowError("kickoff must be a UTC-aware datetime")


@dataclass(frozen=True)
class ShadowForecast:
    fixture: UpcomingFixture
    model_label: str
    model_version: str
    probabilities: Mapping
    baseline_probabilities: Mapping
    observation_cutoff: datetime
    issued_at: datetime
    weight_version_id: str
    model_digest: str
    data_digest: str
    provenance_digest: str
    digest: str = field(default="", init=False)

    def __post_init__(self):
        if not isinstance(self.fixture, UpcomingFixture):
            raise ShadowError("fixture must be an UpcomingFixture")
        for n in ("model_label", "model_version", "weight_version_id", "model_digest",
                  "data_digest", "provenance_digest"):
            _text(n, getattr(self, n))
        if not (_utc(self.observation_cutoff) and _utc(self.issued_at)):
            raise ShadowError("observation_cutoff and issued_at must be UTC-aware datetimes")
        if not self.observation_cutoff <= self.issued_at <= self.fixture.kickoff:
            raise ShadowError("require observation_cutoff <= issued_at <= kickoff")
        _set(self, probabilities=_probs("probabilities", self.probabilities),
             baseline_probabilities=_probs("baseline_probabilities", self.baseline_probabilities))
        _seal(self)


@dataclass(frozen=True)
class ShadowOutcome:
    fixture_id: str
    status: ShadowStatus
    known_at: datetime
    home_goals: int = None
    away_goals: int = None
    actual: str = None
    digest: str = field(default="", init=False)

    def __post_init__(self):
        _seal(self)


@dataclass(frozen=True)
class WeightVersion:
    version_id: str
    parent_id: str
    weights: Mapping
    action: str  # initial | apply | rollback
    source: str  # proposal digest, rollback target version id, or "initial"
    evidence_digest: str
    digest: str = field(default="", init=False)

    def __post_init__(self):
        _set(self, weights=_weights(self.weights))
        _seal(self)


@dataclass(frozen=True)
class LearningProposal:
    base_version_id: str
    weights: Mapping
    evidence_digest: str
    digest: str = field(default="", init=False)

    def __post_init__(self):
        _text("base_version_id", self.base_version_id)
        _text("evidence_digest", self.evidence_digest)
        _set(self, weights=_weights(self.weights))
        _seal(self)


class ShadowLedger:
    """Append-only: forecasts, outcomes, proposals and weight versions are never replaced."""

    def __init__(self, initial_weights):
        self._versions = [WeightVersion("v0", None, initial_weights, "initial", "initial", "")]
        self._forecasts = {}
        self._fixtures = {}
        self._outcomes = {}
        self._proposals = {}
        self._applied = set()

    @property
    def current_version(self):
        return self._versions[-1]

    @property
    def versions(self):
        return tuple(self._versions)

    @property
    def forecasts(self):
        return tuple(self._forecasts.values())

    @property
    def outcomes(self):
        return tuple(self._outcomes.values())

    @property
    def proposals(self):
        return tuple(self._proposals.values())

    def issue(self, forecast):
        if not isinstance(forecast, ShadowForecast):
            raise ShadowError("forecast must be a ShadowForecast")
        key = (forecast.fixture.fixture_id, forecast.model_label, forecast.model_version)
        prior = self._forecasts.get(key)
        if prior is not None:
            if prior.digest == forecast.digest:
                return prior
            raise ShadowConflictError(f"conflicting duplicate forecast {key}")
        if forecast.weight_version_id != self.current_version.version_id:
            raise ShadowError("forecast must reference the current weight version")
        if forecast.fixture.fixture_id in self._outcomes:
            raise ShadowError("fixture already has an outcome")
        known = self._fixtures.setdefault(forecast.fixture.fixture_id, forecast.fixture)
        if known != forecast.fixture:
            raise ShadowConflictError("fixture identity differs from earlier forecasts")
        self._forecasts[key] = forecast
        return forecast

    def resolve(self, fixture_id, status, known_at, final=None):
        up = self._fixtures.get(fixture_id)
        if up is None:
            raise ShadowError("no forecast issued for fixture")
        try:
            status = ShadowStatus(status)
        except ValueError:
            raise ShadowError(f"invalid status {status!r}") from None
        if not _utc(known_at) or known_at < up.kickoff:
            raise ShadowError("known_at must be UTC and >= kickoff")
        if status in SCORED:
            if not isinstance(final, Fixture):
                raise ShadowError("RESOLVED/LATE require a final Fixture")
            if (final.fixture_id, final.home_team, final.away_team, final.kickoff) != (
                    up.fixture_id, up.home_team, up.away_team, up.kickoff):
                raise ShadowError("final fixture identity does not match issued fixture")
            out = ShadowOutcome(fixture_id, status, known_at, final.home_goals, final.away_goals,
                                result_from_goals(final.home_goals, final.away_goals))
        elif final is not None:
            raise ShadowError("UNRESOLVED/CANCELLED must not carry a final score")
        else:
            out = ShadowOutcome(fixture_id, status, known_at)
        prior = self._outcomes.get(fixture_id)
        if prior is not None:
            if prior.digest == out.digest:
                return prior
            raise ShadowConflictError("conflicting duplicate outcome")
        self._outcomes[fixture_id] = out
        return out

    def score(self):
        """Per model label: status counts plus metrics over RESOLVED and LATE only."""
        report = {}
        for label in sorted({f.model_label for f in self._forecasts.values()}):
            counts = {s.value: 0 for s in ShadowStatus}
            counts["PENDING"] = 0
            preds, actuals = [], []
            for f in self._forecasts.values():
                if f.model_label != label:
                    continue
                o = self._outcomes.get(f.fixture.fixture_id)
                counts[o.status.value if o else "PENDING"] += 1
                if o is not None and o.status in SCORED:
                    preds.append(f.probabilities)
                    actuals.append(o.actual)
            report[label] = {"counts": counts,
                             "metrics": evaluate(preds, actuals, RESULTS) if preds else None}
        return report

    def _version(self, version_id):
        for v in self._versions:
            if v.version_id == version_id:
                return v
        raise ShadowError(f"unknown weight version {version_id!r}")

    def propose_weight_update(self, base_version_id, weights, evidence_digest):
        base = self._version(base_version_id)
        proposal = LearningProposal(base_version_id, weights, evidence_digest)
        if set(proposal.weights) != set(base.weights):
            raise ShadowError("proposal weights must cover the base version's labels")
        return self._proposals.setdefault(proposal.digest, proposal)

    def apply_proposal(self, proposal_digest):
        proposal = self._proposals.get(proposal_digest)
        if proposal is None:
            raise ShadowError("unknown proposal")
        if proposal_digest in self._applied:
            raise ShadowError("proposal already applied")
        if proposal.base_version_id != self.current_version.version_id:
            raise ShadowConflictError("proposal base is not the current weight version")
        self._applied.add(proposal_digest)
        return self._append(proposal.weights, "apply", proposal_digest, proposal.evidence_digest)

    def rollback(self, to_version_id):
        target = self._version(to_version_id)
        if target.version_id == self.current_version.version_id:
            raise ShadowError("cannot roll back to the current version")
        return self._append(target.weights, "rollback", target.version_id, "")

    def _append(self, weights, action, source, evidence_digest):
        cur = self.current_version
        v = WeightVersion(f"v{len(self._versions)}", cur.version_id, weights, action, source,
                          evidence_digest)
        self._versions.append(v)
        return v
