"""CPE-10 append-only horse-racing shadow forecast ledger (stdlib only, research only)."""
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from enum import Enum
from types import MappingProxyType

from .canonical import digest
from .racing import (RaceForecast, RaceResult, RacingError, evaluate_races,
                     paired_log_loss_bootstrap)


class RacingShadowError(ValueError):
    pass


class RacingShadowConflictError(RacingShadowError):
    pass


class RacingShadowStatus(str, Enum):
    RESOLVED = "RESOLVED"
    LATE = "LATE"
    UNRESOLVED = "UNRESOLVED"
    CANCELLED = "CANCELLED"


SCORED = (RacingShadowStatus.RESOLVED, RacingShadowStatus.LATE)


def _text(name, v):
    if not isinstance(v, str) or not v.strip():
        raise RacingShadowError(f"{name} must be a non-empty string")


def _utc(name, v):
    if not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() != timedelta(0):
        raise RacingShadowError(f"{name} must be a UTC-aware datetime")


def _seal(obj):
    object.__setattr__(obj, "digest", digest(
        {f.name: getattr(obj, f.name) for f in fields(obj) if f.name != "digest"}))


@dataclass(frozen=True)
class RacingForecastRecord:
    race_id: str
    off_time: datetime
    cutoff: datetime
    issued_at: datetime
    probabilities: dict
    model_label: str
    model_version: str
    data_digest: str
    provenance_digest: str
    digest: str = field(default="", init=False)

    def __post_init__(self):
        for n in ("race_id", "model_label", "model_version", "data_digest", "provenance_digest"):
            _text(n, getattr(self, n))
        for n in ("off_time", "cutoff", "issued_at"):
            _utc(n, getattr(self, n))
        try:
            base = RaceForecast(self.race_id, self.off_time, self.cutoff, self.issued_at,
                                self.probabilities, self.model_label)
        except RacingError as e:
            raise RacingShadowError(str(e)) from None
        object.__setattr__(self, "probabilities", MappingProxyType(dict(base.probabilities)))
        _seal(self)

    def to_forecast(self):
        return RaceForecast(self.race_id, self.off_time, self.cutoff, self.issued_at,
                            self.probabilities, self.model_label)


@dataclass(frozen=True)
class RacingShadowOutcome:
    race_id: str
    status: RacingShadowStatus
    known_at: datetime
    winner: str = None
    digest: str = field(default="", init=False)

    def __post_init__(self):
        _text("race_id", self.race_id)
        _utc("known_at", self.known_at)
        try:
            status = RacingShadowStatus(self.status)
        except ValueError:
            raise RacingShadowError(f"invalid status {self.status!r}") from None
        object.__setattr__(self, "status", status)
        if status in SCORED:
            _text("winner", self.winner)
        elif self.winner is not None:
            raise RacingShadowError(f"{status.value} outcome must not carry a winner")
        _seal(self)


def _key(r):
    return f"{r.model_label}@{r.model_version}"


class RacingShadowLedger:
    def __init__(self):
        self._forecasts = {}
        self._outcomes = {}

    @property
    def forecasts(self):
        return tuple(self._forecasts.values())

    @property
    def outcomes(self):
        return tuple(self._outcomes.values())

    def _race_forecasts(self, race_id):
        return [r for r in self._forecasts.values() if r.race_id == race_id]

    def issue(self, record):
        if not isinstance(record, RacingForecastRecord):
            raise RacingShadowError("record must be a RacingForecastRecord")
        key = (record.race_id, record.model_label, record.model_version)
        existing = self._forecasts.get(key)
        if existing is not None:
            if existing.digest == record.digest:
                return existing
            raise RacingShadowConflictError(f"conflicting forecast for {key}")
        if record.race_id in self._outcomes:
            raise RacingShadowError(f"race {record.race_id!r} already has an outcome")
        for other in self._race_forecasts(record.race_id):
            if other.off_time != record.off_time:
                raise RacingShadowConflictError(f"off_time differs for race {record.race_id!r}")
        self._forecasts[key] = record
        return record

    def resolve(self, race_id, status, known_at, winner=None):
        outcome = RacingShadowOutcome(race_id, status, known_at, winner)
        forecasts = self._race_forecasts(race_id)
        if not forecasts:
            raise RacingShadowError(f"no forecast issued for race {race_id!r}")
        existing = self._outcomes.get(race_id)
        if existing is not None:
            if existing.digest == outcome.digest:
                return existing
            raise RacingShadowConflictError(f"conflicting outcome for race {race_id!r}")
        if known_at < forecasts[0].off_time:
            raise RacingShadowError("known_at must not precede off_time")
        if outcome.status in SCORED:
            for r in forecasts:
                if outcome.winner not in r.probabilities:
                    raise RacingShadowError(
                        f"winner {outcome.winner!r} not a runner in {_key(r)} for race {race_id!r}")
        self._outcomes[race_id] = outcome
        return outcome

    def _groups(self):
        groups = {}
        for r in self._forecasts.values():
            groups.setdefault(_key(r), []).append(r)
        return groups

    def _scored(self, records):
        pairs = []
        for r in records:
            o = self._outcomes.get(r.race_id)
            if o is not None and o.status in SCORED:
                pairs.append((r, RaceResult(r.race_id, r.off_time, o.winner, o.known_at)))
        return pairs

    def _report(self, records):
        counts = {s.value: 0 for s in RacingShadowStatus}
        counts["PENDING"] = 0
        for r in records:
            o = self._outcomes.get(r.race_id)
            counts[o.status.value if o is not None else "PENDING"] += 1
        pairs = self._scored(records)
        metrics = None
        if pairs:
            try:
                metrics = evaluate_races([r.to_forecast() for r, _ in pairs],
                                         [res for _, res in pairs])
            except RacingError as e:
                raise RacingShadowError(str(e)) from None
        return {"counts": counts, "metrics": metrics}

    def score(self):
        return {k: self._report(v) for k, v in sorted(self._groups().items())}

    def compare_to_baseline(self, model_label, model_version,
                            baseline_label="market", baseline_version="devig-v1"):
        groups = self._groups()
        names = (f"{model_label}@{model_version}", f"{baseline_label}@{baseline_version}")
        for name in names:
            if name not in groups:
                raise RacingShadowError(f"no forecasts issued for {name}")
        model = {r.race_id: r for r in groups[names[0]]}
        base = {r.race_id: r for r in groups[names[1]]}
        if set(model) != set(base):
            raise RacingShadowError("model and baseline must cover the same race ids")
        for race_id, m in model.items():
            b = base[race_id]
            for attr in ("off_time", "cutoff", "issued_at"):
                if getattr(m, attr) != getattr(b, attr):
                    raise RacingShadowError(f"{attr} mismatch for race {race_id!r}")
            if set(m.probabilities) != set(b.probabilities):
                raise RacingShadowError(f"runner sets differ for race {race_id!r}")
        scored = [r for r, _ in self._scored(groups[names[0]])]
        results = [res for _, res in self._scored(groups[names[0]])]
        try:
            comparison = paired_log_loss_bootstrap(
                [r.to_forecast() for r in scored], [base[r.race_id].to_forecast() for r in scored],
                results)
        except RacingError as e:
            raise RacingShadowError(str(e)) from None
        return {"model": self._report(groups[names[0]]),
                "baseline": self._report(groups[names[1]]),
                "comparison": comparison}
