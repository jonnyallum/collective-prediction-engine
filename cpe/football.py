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


def _nonneg_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _utc(v):
    return isinstance(v, datetime) and v.utcoffset() == timedelta(0)


def _order(f):
    return (f.kickoff, f.fixture_id)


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
            v = getattr(self, n)
            if not isinstance(v, str) or not v.strip():
                raise FootballError(f"{n} must be a non-empty string")
        if self.home_team == self.away_team:
            raise FootballError("home_team and away_team must differ")
        if not _utc(self.kickoff):
            raise FootballError("kickoff must be a UTC-aware datetime")
        if not (_nonneg_int(self.home_goals) and _nonneg_int(self.away_goals)):
            raise FootballError("goals must be non-negative ints")


def result_from_goals(home_goals, away_goals):
    if not (_nonneg_int(home_goals) and _nonneg_int(away_goals)):
        raise FootballError("goals must be non-negative ints")
    return "home" if home_goals > away_goals else "away" if home_goals < away_goals else "draw"


def result_of(fixture):
    return result_from_goals(fixture.home_goals, fixture.away_goals)


@dataclass(frozen=True)
class ChronologicalSplit:
    """train: kickoff < validation_start <= validation: kickoff < test_start <= test."""
    train: tuple
    validation: tuple
    test: tuple
    validation_start: datetime
    test_start: datetime

    def __post_init__(self):
        for n in ("train", "validation", "test"):
            object.__setattr__(self, n, tuple(sorted(getattr(self, n), key=_order)))
        self.validate()

    def validate(self):
        if not (_utc(self.validation_start) and _utc(self.test_start)):
            raise SplitLeakageError("boundaries must be UTC-aware datetimes")
        if self.validation_start >= self.test_start:
            raise SplitLeakageError("validation_start must precede test_start")
        if any(f.kickoff >= self.validation_start for f in self.train):
            raise SplitLeakageError("train fixture at/after validation boundary")
        if any(f.kickoff < self.validation_start or f.kickoff >= self.test_start
               for f in self.validation):
            raise SplitLeakageError("validation fixture outside [validation_start, test_start)")
        if any(f.kickoff < self.test_start for f in self.test):
            raise SplitLeakageError("test fixture before test boundary")
        ids = [f.fixture_id for f in self.train + self.validation + self.test]
        if len(set(ids)) != len(ids):
            raise SplitLeakageError("fixture_id appears more than once")

    @classmethod
    def from_fixtures(cls, fixtures, validation_start, test_start):
        fx = tuple(fixtures)
        return cls(
            train=tuple(f for f in fx if f.kickoff < validation_start),
            validation=tuple(f for f in fx if validation_start <= f.kickoff < test_start),
            test=tuple(f for f in fx if f.kickoff >= test_start),
            validation_start=validation_start,
            test_start=test_start,
        )


class FrequencyBaseline:
    """Empirical 1X2 rates with additive smoothing: (count + s) / (n + 3s)."""

    def __init__(self, smoothing=1.0):
        if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)) \
                or not math.isfinite(smoothing) or smoothing < 0:
            raise FootballError("smoothing must be a finite non-negative number")
        self.smoothing = float(smoothing)
        self.counts = dict.fromkeys(RESULTS, 0)

    def fit(self, fixtures):
        self.counts = dict.fromkeys(RESULTS, 0)
        for f in fixtures:
            self.counts[result_of(f)] += 1
        return self

    def predict(self, fixture=None):
        denom = sum(self.counts.values()) + self.smoothing * len(RESULTS)
        if denom <= 0:
            raise FootballError("no data and zero smoothing")
        return MappingProxyType({r: (self.counts[r] + self.smoothing) / denom for r in RESULTS})


class EloModel:
    """Elo ratings updated strictly in kickoff order.

    expected_score(home, away) = 1 / (1 + 10 ** (-(R_home + home_advantage - R_away) / 400)).
    1X2 mapping: p_draw = draw_base * 2 * min(E, 1 - E) (largest when teams are even),
    p_home = E - p_draw / 2, p_away = 1 - E - p_draw / 2. Sums to 1 and home + draw/2 == E.
    """

    def __init__(self, initial_rating=1500.0, home_advantage=65.0, k_factor=20.0, draw_base=0.28):
        for v in (initial_rating, home_advantage, k_factor, draw_base):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise FootballError("Elo parameters must be finite numbers")
        if k_factor < 0 or not 0 <= draw_base <= 1:
            raise FootballError("k_factor must be >= 0 and draw_base in [0, 1]")
        self.initial_rating = float(initial_rating)
        self.home_advantage = float(home_advantage)
        self.k_factor = float(k_factor)
        self.draw_base = float(draw_base)
        self.reset()

    def reset(self):
        self.ratings = {}
        self._seen = set()
        self._last_kickoff = None

    def rating(self, team):
        return self.ratings.get(team, self.initial_rating)

    def expected_score(self, home_team, away_team):
        diff = self.rating(home_team) + self.home_advantage - self.rating(away_team)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def predict(self, fixture):
        e = self.expected_score(fixture.home_team, fixture.away_team)
        draw = self.draw_base * 2.0 * min(e, 1.0 - e)
        return MappingProxyType({"home": e - draw / 2.0, "draw": draw, "away": 1.0 - e - draw / 2.0})

    def update(self, fixture):
        if self._last_kickoff is not None and fixture.kickoff < self._last_kickoff:
            raise FootballError("Elo updates must be in chronological order")
        if fixture.fixture_id in self._seen:
            raise FootballError("fixture already applied")
        score = {"home": 1.0, "draw": 0.5, "away": 0.0}[result_of(fixture)]
        delta = self.k_factor * (score - self.expected_score(fixture.home_team, fixture.away_team))
        self.ratings[fixture.home_team] = self.rating(fixture.home_team) + delta
        self.ratings[fixture.away_team] = self.rating(fixture.away_team) - delta
        self._seen.add(fixture.fixture_id)
        self._last_kickoff = fixture.kickoff

    def fit(self, fixtures):
        self.reset()
        for f in sorted(fixtures, key=_order):
            self.update(f)
        return self
