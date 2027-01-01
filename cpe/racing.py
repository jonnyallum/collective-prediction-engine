"""CPE-06 horse-racing layer: multi-runner probabilities, de-vigging, scoring, paired bootstrap."""
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from numbers import Real
from types import MappingProxyType
from typing import Mapping

STATUSES = ("OFFICIAL", "AMENDED", "ABANDONED")
SUM_TOLERANCE = 1e-9


class RacingError(ValueError):
    pass


def _real(value, what):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RacingError(f"{what} must be a real number, not {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise RacingError(f"{what} must be finite")
    return value


def _name(value, what):
    if not isinstance(value, str) or not value:
        raise RacingError(f"{what} must be a non-empty string")
    return value


def _utc(value, what):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise RacingError(f"{what} must be a UTC-aware datetime")
    return value


def validate_race_probabilities(probs):
    if not isinstance(probs, Mapping) or not probs:
        raise RacingError("probabilities must be a non-empty mapping")
    out = {}
    for name, p in probs.items():
        _name(name, "runner name")
        p = _real(p, f"probability for {name!r}")
        if p < 0:
            raise RacingError(f"probability for {name!r} must be non-negative")
        out[name] = p
    if abs(math.fsum(out.values()) - 1.0) > SUM_TOLERANCE:
        raise RacingError("probabilities must sum to 1")
    return out


def _implied(decimal_odds):
    if not isinstance(decimal_odds, Mapping) or not decimal_odds:
        raise RacingError("decimal_odds must be a non-empty mapping")
    implied = {}
    for name, odds in decimal_odds.items():
        _name(name, "runner name")
        odds = _real(odds, f"odds for {name!r}")
        if odds <= 1:
            raise RacingError(f"odds for {name!r} must be greater than 1")
        implied[name] = 1.0 / odds
    return implied


def devig_market(decimal_odds):
    implied = _implied(decimal_odds)
    total = math.fsum(implied.values())
    return {name: v / total for name, v in implied.items()}


def market_overround(decimal_odds):
    return math.fsum(_implied(decimal_odds).values()) - 1.0


@dataclass(frozen=True)
class RaceResult:
    race_id: str
    off_time: datetime
    winner: str
    known_at: datetime
    status: str = "OFFICIAL"

    def __post_init__(self):
        _name(self.race_id, "race_id")
        _name(self.winner, "winner")
        _utc(self.off_time, "off_time")
        _utc(self.known_at, "known_at")
        if self.known_at < self.off_time:
            raise RacingError("known_at must not precede off_time")
        if self.status not in STATUSES:
            raise RacingError(f"status must be one of {STATUSES}")


@dataclass(frozen=True)
class RaceForecast:
    race_id: str
    off_time: datetime
    cutoff: datetime
    issued_at: datetime
    probabilities: Mapping
    model_label: str = "model"

    def __post_init__(self):
        _name(self.race_id, "race_id")
        _name(self.model_label, "model_label")
        _utc(self.off_time, "off_time")
        _utc(self.cutoff, "cutoff")
        _utc(self.issued_at, "issued_at")
        if not self.cutoff <= self.issued_at <= self.off_time:
            raise RacingError("require cutoff <= issued_at <= off_time")
        object.__setattr__(
            self, "probabilities", MappingProxyType(validate_race_probabilities(self.probabilities))
        )


def race_log_loss(probs, winner):
    probs = validate_race_probabilities(probs)
    if winner not in probs:
        raise RacingError(f"winner {winner!r} not among runners")
    p = probs[winner]
    if p == 0:
        raise RacingError("winner has zero probability")
    return -math.log(p)


def race_brier(probs, winner):
    probs = validate_race_probabilities(probs)
    if winner not in probs:
        raise RacingError(f"winner {winner!r} not among runners")
    return math.fsum((p - (1.0 if name == winner else 0.0)) ** 2 for name, p in probs.items())


def _index(items, cls, label):
    out = {}
    for item in items:
        if not isinstance(item, cls):
            raise RacingError(f"{label} must contain {cls.__name__} objects")
        if item.race_id in out:
            raise RacingError(f"duplicate {label} race_id {item.race_id!r}")
        out[item.race_id] = item
    return out


def _match(forecasts, results, label="forecasts"):
    fmap = _index(forecasts, RaceForecast, label)
    rmap = _index(results, RaceResult, "results")
    missing = sorted(set(fmap) ^ set(rmap))
    if missing:
        raise RacingError(f"race_ids without one-to-one {label}/results match: {missing}")
    pairs = []
    for race_id in sorted(fmap):
        f, r = fmap[race_id], rmap[race_id]
        if f.off_time != r.off_time:
            raise RacingError(f"off_time mismatch for race {race_id!r}")
        pairs.append((f, r))
    return pairs


def evaluate_races(forecasts, results):
    pairs = _match(forecasts, results)
    abandoned = sum(1 for _, r in pairs if r.status == "ABANDONED")
    ll, br, wp, hits = [], [], [], 0
    for f, r in pairs:
        if r.status == "ABANDONED":
            continue
        probs = f.probabilities
        ll.append(race_log_loss(probs, r.winner))
        br.append(race_brier(probs, r.winner))
        wp.append(probs[r.winner])
        top = max(probs.values())
        leaders = [name for name, p in probs.items() if p == top]
        hits += leaders == [r.winner]
    n = len(ll)
    return {
        "n": n,
        "abandoned_count": abandoned,
        "mean_log_loss": math.fsum(ll) / n if n else None,
        "mean_brier": math.fsum(br) / n if n else None,
        "mean_winner_probability": math.fsum(wp) / n if n else None,
        "top_pick_accuracy": hits / n if n else None,
    }


def _percentile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def paired_log_loss_bootstrap(model_forecasts, baseline_forecasts, results, samples=2000, seed=0):
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise RacingError("samples must be an integer >= 1")
    results = list(results)
    model_pairs = _match(model_forecasts, results, "model forecasts")
    base_pairs = _match(baseline_forecasts, results, "baseline forecasts")
    diffs = []
    for (m, r), (b, _) in zip(model_pairs, base_pairs):
        if set(m.probabilities) != set(b.probabilities):
            raise RacingError(f"runner sets differ for race {r.race_id!r}")
        if r.status == "ABANDONED":
            continue
        diffs.append(race_log_loss(m.probabilities, r.winner) - race_log_loss(b.probabilities, r.winner))
    n = len(diffs)
    if n < 1:
        raise RacingError("no scored races")
    rng = random.Random(seed)
    means = sorted(math.fsum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {
        "n": n,
        "mean_difference": math.fsum(diffs) / n,
        "ci_low": _percentile(means, 0.025),
        "ci_high": _percentile(means, 0.975),
        "samples": samples,
    }
