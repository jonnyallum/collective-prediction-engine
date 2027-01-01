"""CPE-03g chronological form + Elo multinomial logistic regression (stdlib only)."""
import math
from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType

from .football import RESULTS, FootballError, _order, result_of

FORM_WINDOW = 5
NEUTRAL_POINTS = 4.0 / 3.0  # mean of win/draw/loss points for teams without history
NEUTRAL_GD = 0.0
FEATURES = ("elo_expected_home", "home_form_points", "home_form_gd",
            "away_form_points", "away_form_gd")
INITIAL_RATING, HOME_ADVANTAGE, K_FACTOR = 1500.0, 65.0, 20.0


def _num(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    t = sum(e)
    return [v / t for v in e]


def _form(history, team):
    h = history.get(team)
    if not h:
        return NEUTRAL_POINTS, NEUTRAL_GD
    return sum(p for p, _ in h) / len(h), sum(g for _, g in h) / len(h)


def _expected(ratings, home, away):
    diff = ratings.get(home, INITIAL_RATING) + HOME_ADVANTAGE - ratings.get(away, INITIAL_RATING)
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _row(ratings, history, fixture):
    hp, hg = _form(history, fixture.home_team)
    ap, ag = _form(history, fixture.away_team)
    return [_expected(ratings, fixture.home_team, fixture.away_team), hp, hg, ap, ag]


def _advance(ratings, history, f):
    e = _expected(ratings, f.home_team, f.away_team)
    score = {"home": 1.0, "draw": 0.5, "away": 0.0}[result_of(f)]
    delta = K_FACTOR * (score - e)
    ratings[f.home_team] = ratings.get(f.home_team, INITIAL_RATING) + delta
    ratings[f.away_team] = ratings.get(f.away_team, INITIAL_RATING) - delta
    gd = f.home_goals - f.away_goals
    pts = (3, 0) if gd > 0 else (0, 3) if gd < 0 else (1, 1)
    for team, p, g in ((f.home_team, pts[0], gd), (f.away_team, pts[1], -gd)):
        history.setdefault(team, deque(maxlen=FORM_WINDOW)).append((p, g))


@dataclass(frozen=True)
class FormLogisticModel:
    l2: float = 1.0
    max_iter: int = 400
    lr: float = 0.5
    weights: tuple = field(default=None, init=False, repr=False)
    means: tuple = field(default=None, init=False, repr=False)
    stds: tuple = field(default=None, init=False, repr=False)
    ratings: dict = field(default=None, init=False, repr=False)
    history: dict = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not _num(self.l2) or self.l2 < 0:
            raise FootballError("l2 must be a finite non-negative number")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise FootballError("max_iter must be an int >= 1")
        if not _num(self.lr) or self.lr <= 0:
            raise FootballError("lr must be a finite positive number")

    def fit(self, fixtures):
        """Train-only fit; features are pre-match state, and the state is frozen afterwards."""
        train = sorted(fixtures, key=_order)
        if not train:
            raise FootballError("cannot fit on an empty training set")
        ratings, history, rows = {}, {}, []
        for f in train:
            rows.append(_row(ratings, history, f))
            _advance(ratings, history, f)
        n, d = len(rows), len(FEATURES)
        means = [math.fsum(r[j] for r in rows) / n for j in range(d)]
        stds = [math.sqrt(math.fsum((r[j] - means[j]) ** 2 for r in rows) / n) or 1.0
                for j in range(d)]
        xs = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in rows]
        ys = [RESULTS.index(result_of(f)) for f in train]
        w = [[0.0] * (d + 1) for _ in RESULTS]  # last column is the unpenalised bias
        for _ in range(self.max_iter):
            grad = [[0.0] * (d + 1) for _ in RESULTS]
            for x, y in zip(xs, ys):
                p = _softmax([sum(wk[j] * x[j] for j in range(d)) + wk[d] for wk in w])
                for k in range(len(RESULTS)):
                    err = p[k] - (k == y)
                    gk = grad[k]
                    for j in range(d):
                        gk[j] += err * x[j]
                    gk[d] += err
            for k in range(len(RESULTS)):
                for j in range(d + 1):
                    pen = self.l2 * w[k][j] if j < d else 0.0
                    w[k][j] -= self.lr * (grad[k][j] / n + pen)
        for name, val in (("weights", tuple(tuple(r) for r in w)), ("means", tuple(means)),
                          ("stds", tuple(stds)), ("ratings", ratings), ("history", history)):
            object.__setattr__(self, name, val)
        return self

    def predict(self, fixture):
        if self.weights is None:
            raise FootballError("model is not fitted")
        row = _row(self.ratings, self.history, fixture)  # frozen train state; never updated
        x = [(v - m) / s for v, m, s in zip(row, self.means, self.stds)]
        d = len(x)
        p = _softmax([sum(wk[j] * x[j] for j in range(d)) + wk[d] for wk in self.weights])
        return MappingProxyType(dict(zip(RESULTS, p)))
