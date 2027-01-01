"""Dixon-Coles low-score football model with optional exponential time decay (stdlib only).

Team attack/defence + home advantage are fit on train only by weighted multiplicative
updates (as in `PoissonModel`); fixture weight is 0.5 ** (age_days / half_life_days), age
measured from the latest training kickoff. `rho` applies the Dixon-Coles tau correction to
the 0-0, 0-1, 1-0 and 1-1 score cells.
"""
from dataclasses import dataclass, field

from .football import FootballError
from .poisson import (MIN_EXPECTED_GOALS, _finite, _int_at_least, _ratio,
                      outcome_probabilities, poisson_pmf)

SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class DixonColesModel:
    smoothing: float = 1.0
    max_iter: int = 200
    tol: float = 1e-9
    max_goals: int = 10
    rho: float = 0.0
    half_life_days: float = None
    mu: float = field(default=None, init=False, compare=False, repr=False)
    home_advantage: float = field(default=None, init=False, compare=False, repr=False)
    attack: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    defence: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        if _finite(self.smoothing, "smoothing") < 0:
            raise FootballError("smoothing must be non-negative")
        _int_at_least(self.max_iter, 1, "max_iter")
        if _finite(self.tol, "tol") <= 0:
            raise FootballError("tol must be positive")
        _int_at_least(self.max_goals, 1, "max_goals")
        _finite(self.rho, "rho")
        if self.half_life_days is not None and _finite(self.half_life_days, "half_life_days") <= 0:
            raise FootballError("half_life_days must be positive or None")

    def fit(self, fixtures):
        """Return a new fitted model (train fixtures only); this instance is unchanged."""
        fx = sorted(fixtures, key=lambda f: (f.kickoff, f.fixture_id))
        if not fx:
            raise FootballError("cannot fit on zero fixtures")
        latest = fx[-1].kickoff
        if self.half_life_days is None:
            w = [1.0] * len(fx)
        else:
            w = [0.5 ** ((latest - f.kickoff).total_seconds() / SECONDS_PER_DAY
                         / self.half_life_days) for f in fx]
        teams = sorted({t for f in fx for t in (f.home_team, f.away_team)})
        att, dfn = dict.fromkeys(teams, 1.0), dict.fromkeys(teams, 1.0)
        total_w = sum(w)
        total_home = sum(x * f.home_goals for x, f in zip(w, fx))
        total = total_home + sum(x * f.away_goals for x, f in zip(w, fx))
        mu = max(total / (2 * total_w), MIN_EXPECTED_GOALS)
        ha, s = 1.0, self.smoothing
        for _ in range(self.max_iter):
            old = (mu, ha, *att.values(), *dfn.values())
            scored, conceded = dict.fromkeys(teams, 0.0), dict.fromkeys(teams, 0.0)
            att_exp = dict.fromkeys(teams, 0.0)
            for x, f in zip(w, fx):
                h, a = f.home_team, f.away_team
                scored[h] += x * f.home_goals
                scored[a] += x * f.away_goals
                conceded[h] += x * f.away_goals
                conceded[a] += x * f.home_goals
                att_exp[h] += x * mu * ha * dfn[a]
                att_exp[a] += x * mu * dfn[h]
            for t in teams:
                att[t] = _ratio(scored[t] + s, att_exp[t] + s)
            dfn_exp = dict.fromkeys(teams, 0.0)
            for x, f in zip(w, fx):
                dfn_exp[f.home_team] += x * mu * att[f.away_team]
                dfn_exp[f.away_team] += x * mu * ha * att[f.home_team]
            for t in teams:
                dfn[t] = _ratio(conceded[t] + s, dfn_exp[t] + s)
            home_base = sum(x * att[f.home_team] * dfn[f.away_team] for x, f in zip(w, fx))
            away_base = sum(x * att[f.away_team] * dfn[f.home_team] for x, f in zip(w, fx))
            ha = max(_ratio(total_home, mu * home_base), MIN_EXPECTED_GOALS)
            mu = max(_ratio(total, ha * home_base + away_base), MIN_EXPECTED_GOALS)
            new = (mu, ha, *att.values(), *dfn.values())
            if max(abs(p - q) for p, q in zip(old, new)) < self.tol:
                break
        fitted = DixonColesModel(self.smoothing, self.max_iter, self.tol, self.max_goals,
                                 self.rho, self.half_life_days)
        for name, value in (("mu", mu), ("home_advantage", ha), ("attack", att),
                            ("defence", dfn)):
            object.__setattr__(fitted, name, value)
        return fitted

    def expected_goals(self, home_team, away_team):
        """(home, away) Poisson means before tau; unseen teams get strength 1. Always > 0."""
        if self.mu is None:
            raise FootballError("model is not fitted")
        a_h, d_h = self.attack.get(home_team, 1.0), self.defence.get(home_team, 1.0)
        a_a, d_a = self.attack.get(away_team, 1.0), self.defence.get(away_team, 1.0)
        return (max(self.mu * self.home_advantage * a_h * d_a, MIN_EXPECTED_GOALS),
                max(self.mu * a_a * d_h, MIN_EXPECTED_GOALS))

    def score_matrix(self, home_team, away_team):
        """Tau-corrected P(home=i, away=j), 0 <= i, j <= max_goals (truncated, not renormalised)."""
        mu_h, mu_a = self.expected_goals(home_team, away_team)
        tau = {(0, 0): 1.0 - mu_h * mu_a * self.rho, (0, 1): 1.0 + mu_h * self.rho,
               (1, 0): 1.0 + mu_a * self.rho, (1, 1): 1.0 - self.rho}
        if any(t < 0 for t in tau.values()):
            raise FootballError("Dixon-Coles tau correction is negative; reduce |rho|")
        ph = [poisson_pmf(k, mu_h) for k in range(self.max_goals + 1)]
        pa = [poisson_pmf(k, mu_a) for k in range(self.max_goals + 1)]
        return tuple(tuple(x * y * tau.get((i, j), 1.0) for j, y in enumerate(pa))
                     for i, x in enumerate(ph))

    def predict(self, fixture):
        return outcome_probabilities(self.score_matrix(fixture.home_team, fixture.away_team))
