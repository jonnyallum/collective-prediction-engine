"""CPE-03g chronological form + Elo multinomial logistic model (stdlib only)."""
import math
from dataclasses import dataclass, field
from types import MappingProxyType

from .football import RESULTS, EloModel, FootballError, result_of

FORM_WINDOW = 5
FEATURES = ("elo_expected_home", "home_form_points", "home_form_goal_diff",
            "away_form_points", "away_form_goal_diff")
NEUTRAL_POINTS, NEUTRAL_GOAL_DIFF = 1.0, 0.0


def _order(f):
    return (f.kickoff, f.fixture_id)


def _form(history, team):
    recent = history.get(team, ())[-FORM_WINDOW:]
    if not recent:
        return NEUTRAL_POINTS, NEUTRAL_GOAL_DIFF
    return (math.fsum(p for p, _ in recent) / len(recent),
            math.fsum(g for _, g in recent) / len(recent))


def _features(elo, history, fixture):
    hp, hg = _form(history, fixture.home_team)
    ap, ag = _form(history, fixture.away_team)
    return (elo.expected_score(fixture.home_team, fixture.away_team), hp, hg, ap, ag)


def _softmax(logits):
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


@dataclass(frozen=True)
class FormLogisticModel:
    """Softmax regression on pre-match Elo expectation and last-5 form, fit on train only.

    State (Elo ratings, team histories, standardisation) is frozen at the end of train; predict()
    never sees or applies any later outcome. L2 acts as multiplicative decay w *= exp(-lr * l2)
    after each data-gradient step (weights only, never the bias), so large l2 shrinks, not diverges.
    """
    l2: float = 1.0
    max_iter: int = 400
    lr: float = 0.5
    weights: tuple = field(default=None, init=False)
    bias: tuple = field(default=None, init=False)
    means: tuple = field(default=None, init=False)
    stds: tuple = field(default=None, init=False)
    _elo: EloModel = field(default=None, init=False, repr=False, compare=False)
    _history: dict = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("l2", "lr"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise FootballError(f"{name} must be a finite number")
        if self.l2 < 0:
            raise FootballError("l2 must be >= 0")
        if self.lr <= 0:
            raise FootballError("lr must be > 0")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise FootballError("max_iter must be an int >= 1")

    def _standardize(self, row):
        return tuple((v - m) / s for v, m, s in zip(row, self.means, self.stds))

    def fit(self, fixtures):
        if self.weights is not None:
            raise FootballError("model is already fitted; it is never refit")
        train = sorted(fixtures, key=_order)
        if not train:
            raise FootballError("cannot fit on an empty train set")
        elo, history = EloModel(1500.0, 65.0, 20.0, 0.28), {}
        rows, labels = [], []
        for f in train:  # features use only state from strictly earlier train fixtures
            rows.append(_features(elo, history, f))
            labels.append(RESULTS.index(result_of(f)))
            elo.update(f)
            hg, ag = f.home_goals, f.away_goals
            pts = {"home": (3, 0), "draw": (1, 1), "away": (0, 3)}[result_of(f)]
            history.setdefault(f.home_team, []).append((pts[0], hg - ag))
            history.setdefault(f.away_team, []).append((pts[1], ag - hg))
        n, d = len(rows), len(FEATURES)
        means = tuple(math.fsum(r[j] for r in rows) / n for j in range(d))
        stds = tuple(math.sqrt(math.fsum((r[j] - means[j]) ** 2 for r in rows) / n) or 1.0
                     for j in range(d))
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "stds", stds)
        xs = [self._standardize(r) for r in rows]
        w = [[0.0] * d for _ in RESULTS]
        b = [0.0] * len(RESULTS)
        decay = math.exp(-self.lr * self.l2)
        for _ in range(self.max_iter):
            gw = [[0.0] * d for _ in RESULTS]
            gb = [0.0] * len(RESULTS)
            for x, y in zip(xs, labels):
                p = _softmax([b[k] + sum(wk * xj for wk, xj in zip(w[k], x))
                              for k in range(len(RESULTS))])
                for k in range(len(RESULTS)):
                    err = p[k] - (k == y)
                    gb[k] += err
                    for j in range(d):
                        gw[k][j] += err * x[j]
            for k in range(len(RESULTS)):
                b[k] -= self.lr * gb[k] / n
                for j in range(d):
                    w[k][j] = (w[k][j] - self.lr * gw[k][j] / n) * decay
        object.__setattr__(self, "weights", tuple(tuple(r) for r in w))
        object.__setattr__(self, "bias", tuple(b))
        object.__setattr__(self, "_elo", elo)
        object.__setattr__(self, "_history", {t: tuple(h[-FORM_WINDOW:]) for t, h in history.items()})
        return self

    def predict(self, fixture):
        if self.weights is None:
            raise FootballError("model is not fitted")
        x = self._standardize(_features(self._elo, self._history, fixture))
        p = _softmax([self.bias[k] + sum(wk * xj for wk, xj in zip(self.weights[k], x))
                      for k in range(len(RESULTS))])
        total = math.fsum(p)
        return MappingProxyType({r: v / total for r, v in zip(RESULTS, p)})
