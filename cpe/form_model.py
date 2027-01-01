"""CPE-03g chronological form + Elo multinomial logistic model (stdlib only).

Features per fixture, from state strictly before kickoff: Elo expected home score (start 1500,
home advantage 65, K 20), and each side's last-5 average points and goal difference. Fixtures
sharing a kickoff are featurised together from the pre-kickoff state before any of their results
are applied. State is frozen at the end of the training fixtures; predict() never updates it.
"""
import math
from dataclasses import dataclass, field
from itertools import groupby
from operator import mul
from types import MappingProxyType

from .football import RESULTS, FootballError, result_of
from .poisson import _finite, _int_at_least

INITIAL, HOME_ADV, K_FACTOR, WINDOW = 1500.0, 65.0, 20.0, 5
NEUTRAL_POINTS, NEUTRAL_GD = 1.0, 0.0
N_FEATURES = 5
_SCORE = {"home": 1.0, "draw": 0.5, "away": 0.0}
_POINTS = {"home": (3, 0), "draw": (1, 1), "away": (0, 3)}


def _expected(ratings, home, away):
    diff = ratings.get(home, INITIAL) + HOME_ADV - ratings.get(away, INITIAL)
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _form(history, team):
    games = history.get(team)
    if not games:
        return NEUTRAL_POINTS, NEUTRAL_GD
    return (sum(p for p, _ in games) / len(games), sum(g for _, g in games) / len(games))


def _features(ratings, history, home, away):
    hp, hg = _form(history, home)
    ap, ag = _form(history, away)
    return (_expected(ratings, home, away), hp, hg, ap, ag)


def _replay(fixtures):
    """Return ([(fixture, features, result)], ratings, history) with simultaneous kickoffs batched."""
    ratings, history, rows = {}, {}, []
    ordered = sorted(fixtures, key=lambda f: (f.kickoff, f.fixture_id))
    for _, group in groupby(ordered, key=lambda f: f.kickoff):
        group = list(group)
        deltas = {}
        for f in group:  # every feature/update below reads the pre-kickoff state only
            feats = _features(ratings, history, f.home_team, f.away_team)
            res = result_of(f)
            rows.append((f, feats, res))
            d = K_FACTOR * (_SCORE[res] - feats[0])
            deltas[f.home_team] = deltas.get(f.home_team, 0.0) + d
            deltas[f.away_team] = deltas.get(f.away_team, 0.0) - d
        for team, d in deltas.items():
            ratings[team] = ratings.get(team, INITIAL) + d
        for f in group:
            hp, ap = _POINTS[result_of(f)]
            gd = f.home_goals - f.away_goals
            for team, pts, diff in ((f.home_team, hp, gd), (f.away_team, ap, -gd)):
                history[team] = (history.get(team, ()) + ((pts, diff),))[-WINDOW:]
    return rows, ratings, history


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


@dataclass(frozen=True)
class FormLogisticModel:
    l2: float = 1.0
    max_iter: int = 400
    lr: float = 0.5
    weights: tuple = field(default=None, init=False, compare=False, repr=False)
    means: tuple = field(default=None, init=False, compare=False, repr=False)
    stds: tuple = field(default=None, init=False, compare=False, repr=False)
    ratings: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    history: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        if _finite(self.l2, "l2") < 0:
            raise FootballError("l2 must be non-negative")
        _int_at_least(self.max_iter, 1, "max_iter")
        if _finite(self.lr, "lr") <= 0:
            raise FootballError("lr must be positive")

    def fit(self, fixtures):
        """Return a new fitted model (train fixtures only); this instance is unchanged."""
        rows, ratings, history = _replay(fixtures)
        if not rows:
            raise FootballError("cannot fit on zero fixtures")
        n = len(rows)
        means = tuple(sum(r[1][j] for r in rows) / n for j in range(N_FEATURES))
        stds = tuple(math.sqrt(sum((r[1][j] - means[j]) ** 2 for r in rows) / n) or 1.0
                     for j in range(N_FEATURES))
        xs = [tuple((v - m) / s for v, m, s in zip(r[1], means, stds)) + (1.0,) for r in rows]
        ys = [RESULTS.index(r[2]) for r in rows]
        w = [[0.0] * (N_FEATURES + 1) for _ in RESULTS]  # last column is the unpenalised bias
        shrink = math.exp(-self.lr * self.l2)
        for _ in range(self.max_iter):
            grad = [[0.0] * (N_FEATURES + 1) for _ in RESULTS]
            for x, y in zip(xs, ys):
                p = _softmax([sum(map(mul, wk, x)) for wk in w])
                for k, gk in enumerate(grad):
                    c = p[k] - (1.0 if k == y else 0.0)
                    for j, v in enumerate(x):
                        gk[j] += c * v
            for wk, gk in zip(w, grad):
                for j in range(N_FEATURES + 1):
                    pen = self.l2 * wk[j] if j < N_FEATURES else 0.0
                    wk[j] -= self.lr * (gk[j] / n + pen)
                for j in range(N_FEATURES):
                    wk[j] *= shrink
        fitted = FormLogisticModel(self.l2, self.max_iter, self.lr)
        for name, value in (("weights", tuple(tuple(wk) for wk in w)), ("means", means),
                            ("stds", stds), ("ratings", ratings), ("history", history)):
            object.__setattr__(fitted, name, value)
        return fitted

    def predict(self, fixture):
        if self.weights is None:
            raise FootballError("model is not fitted")
        feats = _features(self.ratings, self.history, fixture.home_team, fixture.away_team)
        x = tuple((v - m) / s for v, m, s in zip(feats, self.means, self.stds)) + (1.0,)
        p = _softmax([sum(map(mul, wk, x)) for wk in self.weights])
        return MappingProxyType(dict(zip(RESULTS, p)))
