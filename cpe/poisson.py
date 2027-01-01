"""Independent-Poisson football score model and deterministic Monte Carlo (stdlib only).

Model: home goals ~ Poisson(mu * home_advantage * attack[h] * defence[a]),
       away goals ~ Poisson(mu * attack[a] * defence[h]), independent.
Score matrices are truncated at `max_goals` per side; see `PoissonModel.score_matrix`.
"""
import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from types import MappingProxyType

from .football import RESULTS, FootballError

MIN_EXPECTED_GOALS = 1e-3


def _int_at_least(v, lo, name):
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise FootballError(f"{name} must be an int >= {lo}")
    return v


def _finite(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise FootballError(f"{name} must be a finite number")
    return float(v)


def _ratio(num, den):
    return num / den if den > 0 else 1.0


def poisson_pmf(k, mu):
    """P(X = k) for X ~ Poisson(mu), computed in log space."""
    _int_at_least(k, 0, "k")
    mu = _finite(mu, "mu")
    if mu < 0:
        raise FootballError("mu must be non-negative")
    if mu == 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-mu + k * math.log(mu) - math.lgamma(k + 1))


def outcome_probabilities(matrix):
    """Normalised home/draw/away probabilities from a score matrix (rows = home goals)."""
    total = home = draw = 0.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            total += p
            if i > j:
                home += p
            elif i == j:
                draw += p
    if total <= 0:
        raise FootballError("score matrix has no mass")
    home, draw = home / total, draw / total
    return MappingProxyType({"home": home, "draw": draw, "away": max(0.0, 1.0 - home - draw)})


@dataclass(frozen=True)
class SimulationResult:
    n: int
    seed: int
    max_goals: int
    probabilities: MappingProxyType
    standard_errors: MappingProxyType
    score_frequencies: MappingProxyType


class PoissonModel:
    """Attack/defence/home-advantage Poisson model fit by regularised multiplicative updates.

    Each team's attack and defence strength has a Gamma-style prior with mean 1 worth
    `smoothing` pseudo-goals, so sparse teams shrink toward league average; unseen
    teams use strength 1. Fixtures are processed in (kickoff, fixture_id) order and
    teams in sorted order, so fitting is deterministic and input-order independent.
    """

    def __init__(self, smoothing=1.0, max_iter=200, tol=1e-9):
        self.smoothing = _finite(smoothing, "smoothing")
        if self.smoothing < 0:
            raise FootballError("smoothing must be non-negative")
        self.max_iter = _int_at_least(max_iter, 1, "max_iter")
        self.tol = _finite(tol, "tol")
        if self.tol <= 0:
            raise FootballError("tol must be positive")
        self.mu = self.home_advantage = None
        self.attack, self.defence = {}, {}

    def fit(self, fixtures):
        fx = sorted(fixtures, key=lambda f: (f.kickoff, f.fixture_id))
        if not fx:
            raise FootballError("cannot fit on zero fixtures")
        teams = sorted({t for f in fx for t in (f.home_team, f.away_team)})
        att = dict.fromkeys(teams, 1.0)
        dfn = dict.fromkeys(teams, 1.0)
        total_home = sum(f.home_goals for f in fx)
        total = total_home + sum(f.away_goals for f in fx)
        mu = max(total / (2 * len(fx)), MIN_EXPECTED_GOALS)
        ha, s = 1.0, self.smoothing
        for _ in range(self.max_iter):
            old = (mu, ha, *att.values(), *dfn.values())
            scored = dict.fromkeys(teams, 0.0)
            conceded = dict.fromkeys(teams, 0.0)
            att_exp = dict.fromkeys(teams, 0.0)
            for f in fx:
                h, a = f.home_team, f.away_team
                scored[h] += f.home_goals
                scored[a] += f.away_goals
                conceded[h] += f.away_goals
                conceded[a] += f.home_goals
                att_exp[h] += mu * ha * dfn[a]
                att_exp[a] += mu * dfn[h]
            for t in teams:
                att[t] = _ratio(scored[t] + s, att_exp[t] + s)
            dfn_exp = dict.fromkeys(teams, 0.0)
            for f in fx:
                h, a = f.home_team, f.away_team
                dfn_exp[h] += mu * att[a]
                dfn_exp[a] += mu * ha * att[h]
            for t in teams:
                dfn[t] = _ratio(conceded[t] + s, dfn_exp[t] + s)
            home_base = sum(att[f.home_team] * dfn[f.away_team] for f in fx)
            away_base = sum(att[f.away_team] * dfn[f.home_team] for f in fx)
            ha = max(_ratio(total_home, mu * home_base), MIN_EXPECTED_GOALS)
            mu = max(_ratio(total, ha * home_base + away_base), MIN_EXPECTED_GOALS)
            new = (mu, ha, *att.values(), *dfn.values())
            if max(abs(x - y) for x, y in zip(old, new)) < self.tol:
                break
        self.mu, self.home_advantage = mu, ha
        self.attack, self.defence = att, dfn
        return self

    def expected_goals(self, home_team, away_team):
        """(home, away) Poisson means; unseen teams get average strength 1. Always > 0."""
        if self.mu is None:
            raise FootballError("model is not fitted")
        a_h, d_h = self.attack.get(home_team, 1.0), self.defence.get(home_team, 1.0)
        a_a, d_a = self.attack.get(away_team, 1.0), self.defence.get(away_team, 1.0)
        return (max(self.mu * self.home_advantage * a_h * d_a, MIN_EXPECTED_GOALS),
                max(self.mu * a_a * d_h, MIN_EXPECTED_GOALS))

    def score_matrix(self, home_team, away_team, max_goals=10):
        """Raw P(home=i, away=j) for 0 <= i, j <= max_goals as a tuple of row tuples.

        Goals above `max_goals` are truncated, not renormalised: the matrix sums to
        1 - tail, where tail is below 1e-6 for means up to ~3 at the default of 10.
        `predict` and `simulate` renormalise over the truncated support.
        """
        _int_at_least(max_goals, 1, "max_goals")
        mu_h, mu_a = self.expected_goals(home_team, away_team)
        ph = [poisson_pmf(k, mu_h) for k in range(max_goals + 1)]
        pa = [poisson_pmf(k, mu_a) for k in range(max_goals + 1)]
        return tuple(tuple(x * y for y in pa) for x in ph)

    def predict(self, fixture, max_goals=10):
        return outcome_probabilities(
            self.score_matrix(fixture.home_team, fixture.away_team, max_goals))

    def simulate(self, home_team, away_team, n, seed, max_goals=10):
        """Sample n scores from the normalised truncated matrix with random.Random(seed)."""
        _int_at_least(n, 1, "n")
        _int_at_least(seed, 0, "seed")
        matrix = self.score_matrix(home_team, away_team, max_goals)
        cells = [(i, j) for i in range(max_goals + 1) for j in range(max_goals + 1)]
        cum, acc = [], 0.0
        for i, j in cells:
            acc += matrix[i][j]
            cum.append(acc)
        rng = random.Random(seed)
        counts = {}
        for _ in range(n):
            idx = min(bisect_right(cum, rng.random() * acc), len(cells) - 1)
            counts[cells[idx]] = counts.get(cells[idx], 0) + 1
        outcomes = dict.fromkeys(RESULTS, 0)
        for (i, j), c in counts.items():
            outcomes["home" if i > j else "away" if i < j else "draw"] += c
        probs = {r: outcomes[r] / n for r in RESULTS}
        return SimulationResult(
            n=n, seed=seed, max_goals=max_goals,
            probabilities=MappingProxyType(probs),
            standard_errors=MappingProxyType(
                {r: math.sqrt(p * (1 - p) / n) for r, p in probs.items()}),
            score_frequencies=MappingProxyType({k: counts[k] / n for k in sorted(counts)}))
