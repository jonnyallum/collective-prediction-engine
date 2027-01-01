"""Football 1X2 fixtures, chronological splits, and baseline models (stdlib only)."""
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType

RESULTS = ("home", "draw", "away")


class FootballError(ValueError):
    pass


class SplitLeakageError(FootballError):
    pass


def _name(v, label):
    if not isinstance(v, str) or not v.strip():
        raise FootballError(f"{label} must be a non-empty string")


def _utc(v, label):
    if not isinstance(v, datetime) or v.utcoffset() != timedelta(0):
        raise FootballError(f"{label} must be a UTC-aware datetime")


@dataclass(frozen=True)
class Fixture:
    fixture_id: str
    kickoff: datetime
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int

    def __post_init__(self):
        for n in ("fixture_id", "home_team", "away_team"):
            _name(getattr(self, n), n)
        _utc(self.kickoff, "kickoff")
        if self.home_team == self.away_team:
            raise FootballError("home_team and away_team must differ")
        for n in ("home_goals", "away_goals"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise FootballError(f"{n} must be a non-negative int")


def result_from_goals(home_goals, away_goals):
    return "home" if home_goals > away_goals else "away" if home_goals < away_goals else "draw"


def result_of(fixture):
    return result_from_goals(fixture.home_goals, fixture.away_goals)


def chronological(fixtures):
    return tuple(sorted(fixtures, key=lambda f: (f.kickoff, f.fixture_id)))


@dataclass(frozen=True)
class ChronologicalSplit:
    """train < val_start <= val < test_start <= test (by kickoff); sets are disjoint."""
    train: tuple
    val: tuple
    test: tuple
    val_start: datetime
    test_start: datetime

    def __post_init__(self):
        _utc(self.val_start, "val_start")
        _utc(self.test_start, "test_start")
        if self.val_start >= self.test_start:
            raise SplitLeakageError("val_start must precede test_start")
        sets = {n: chronological(getattr(self, n)) for n in ("train", "val", "test")}
        for n, fs in sets.items():
            if not all(isinstance(f, Fixture) for f in fs):
                raise FootballError(f"{n} must contain only Fixture objects")
            object.__setattr__(self, n, fs)
        if any(f.kickoff >= self.val_start for f in self.train):
            raise SplitLeakageError("train fixture at/after validation boundary")
        if any(not self.val_start <= f.kickoff < self.test_start for f in self.val):
            raise SplitLeakageError("validation fixture outside [val_start, test_start)")
        if any(f.kickoff < self.test_start for f in self.test):
            raise SplitLeakageError("test fixture before test boundary")
        ids = [f.fixture_id for fs in sets.values() for f in fs]
        if len(ids) != len(set(ids)):
            raise SplitLeakageError("duplicate fixture_id across/within splits")

    @classmethod
    def from_fixtures(cls, fixtures, val_start, test_start):
        fs = list(fixtures)
        return cls(
            tuple(f for f in fs if f.kickoff < val_start),
            tuple(f for f in fs if val_start <= f.kickoff < test_start),
            tuple(f for f in fs if f.kickoff >= test_start),
            val_start, test_start,
        )


class FrequencyBaseline:
    """Empirical 1X2 rates with additive smoothing: (count + s) / (n + 3 s)."""
    name = "frequency"

    def __init__(self, smoothing=1.0):
        if (isinstance(smoothing, bool) or not isinstance(smoothing, (int, float))
                or not math.isfinite(smoothing) or smoothing < 0):
            raise FootballError("smoothing must be finite and >= 0")
        self.smoothing = float(smoothing)
        self._probs = None

    def fit(self, fixtures):
        counts = {r: 0 for r in RESULTS}
        for f in fixtures:
            counts[result_of(f)] += 1
        total = sum(counts.values()) + 3 * self.smoothing
        if total == 0:
            raise FootballError("cannot fit on zero fixtures without smoothing")
        self._probs = MappingProxyType(
            {r: (counts[r] + self.smoothing) / total for r in RESULTS})
        return self

    def predict(self, fixture):
        if self._probs is None:
            raise FootballError("model is not fitted")
        return self._probs


class EloModel:
    """Elo ratings updated strictly in chronological order from final results.

    Expected home score E = 1 / (1 + 10 ** (-(R_home + home_advantage - R_away) / 400)).
    1X2 mapping: p_draw = draw_max * 4 * E * (1 - E); p_home = E - p_draw / 2;
    p_away = 1 - E - p_draw / 2. This sums to 1 and keeps p_home + p_draw / 2 == E.
    Update: S = 1 / 0.5 / 0 for home win / draw / away win; home += K (S - E), away -= K (S - E).
    """
    name = "elo"

    def __init__(self, initial_rating=1500.0, home_advantage=60.0, k_factor=20.0, draw_max=0.30):
        for n, v in (("initial_rating", initial_rating), ("home_advantage", home_advantage),
                     ("k_factor", k_factor), ("draw_max", draw_max)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise FootballError(f"{n} must be a finite number")
        if k_factor < 0 or not 0 <= draw_max <= 0.5:
            raise FootballError("k_factor must be >= 0 and draw_max in [0, 0.5]")
        self.initial_rating = float(initial_rating)
        self.home_advantage = float(home_advantage)
        self.k_factor = float(k_factor)
        self.draw_max = float(draw_max)
        self._reset()

    def _reset(self):
        self._ratings = {}
        self._last_kickoff = None

    @property
    def ratings(self):
        return MappingProxyType(dict(self._ratings))

    def rating(self, team):
        return self._ratings.get(team, self.initial_rating)

    def expected_score(self, home_team, away_team):
        diff = self.rating(home_team) + self.home_advantage - self.rating(away_team)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def predict(self, fixture):
        e = self.expected_score(fixture.home_team, fixture.away_team)
        draw = self.draw_max * 4.0 * e * (1.0 - e)
        return MappingProxyType(
            {"home": e - draw / 2.0, "draw": draw, "away": 1.0 - e - draw / 2.0})

    def update(self, fixture):
        if self._last_kickoff is not None and fixture.kickoff < self._last_kickoff:
            raise SplitLeakageError("Elo updates must be in chronological order")
        e = self.expected_score(fixture.home_team, fixture.away_team)
        s = {"home": 1.0, "draw": 0.5, "away": 0.0}[result_of(fixture)]
        delta = self.k_factor * (s - e)
        self._ratings[fixture.home_team] = self.rating(fixture.home_team) + delta
        self._ratings[fixture.away_team] = self.rating(fixture.away_team) - delta
        self._last_kickoff = fixture.kickoff

    def fit(self, fixtures):
        self._reset()
        for f in chronological(fixtures):
            self.update(f)
        return self
