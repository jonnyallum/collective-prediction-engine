import math
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    ChronologicalSplit, Fixture, FootballError, PoissonModel, RESULTS,
    poisson_pmf, run_backtest,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
BASE = {"A": 2, "C": 1, "B": 0}


def league(rounds=6):
    """Synthetic double round robin: a team scores BASE[team], +1 at home."""
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(BASE, 2):
            out.append(Fixture(f"f{day}", T0 + timedelta(days=day), h, a,
                               BASE[h] + 1, BASE[a]))
            day += 1
    return out


@pytest.fixture(scope="module")
def model():
    return PoissonModel().fit(league())


def test_pmf_known_values():
    assert poisson_pmf(0, 1.0) == pytest.approx(math.exp(-1))
    assert poisson_pmf(2, 1.5) == pytest.approx(math.exp(-1.5) * 1.125)
    assert poisson_pmf(3, 2.0) == pytest.approx(math.exp(-2) * 8 / 6)
    assert poisson_pmf(0, 0.0) == 1.0 and poisson_pmf(1, 0.0) == 0.0
    assert sum(poisson_pmf(k, 2.5) for k in range(60)) == pytest.approx(1.0)


def test_score_matrix_sums_to_one(model):
    m = model.score_matrix("A", "B", max_goals=40)
    assert len(m) == 41 and all(len(r) == 41 for r in m)
    assert sum(map(sum, m)) == pytest.approx(1.0, abs=1e-9)
    small = model.score_matrix("A", "B", max_goals=1)
    assert sum(map(sum, small)) < 1.0


def test_1x2_coherent_with_matrix(model):
    f = Fixture("x", T0 + timedelta(days=99), "A", "C", 0, 0)
    p = model.predict(f)
    m = model.score_matrix("A", "C")
    tot = sum(map(sum, m))
    home = sum(m[i][j] for i in range(11) for j in range(11) if i > j) / tot
    draw = sum(m[i][i] for i in range(11)) / tot
    assert set(p) == set(RESULTS)
    assert p["home"] == pytest.approx(home) and p["draw"] == pytest.approx(draw)
    assert sum(p.values()) == pytest.approx(1.0)
    with pytest.raises(TypeError):
        p["home"] = 0.5


def test_unseen_team_fallback(model):
    h, a = model.expected_goals("NEW1", "NEW2")
    assert h == pytest.approx(model.mu * model.home_advantage)
    assert a == pytest.approx(model.mu)
    assert h > 0 and a > 0
    p = model.predict(Fixture("u", T0, "NEW1", "A", 0, 0))
    assert sum(p.values()) == pytest.approx(1.0) and all(v > 0 for v in p.values())


def test_directional_fit(model):
    assert model.home_advantage > 1.0
    assert model.expected_goals("A", "B")[0] > model.expected_goals("C", "B")[0]
    assert model.expected_goals("A", "C")[0] > model.expected_goals("B", "C")[0]
    assert model.expected_goals("A", "C")[0] > model.expected_goals("C", "A")[1]
    assert model.expected_goals("C", "B")[0] > model.expected_goals("C", "A")[0]


def test_all_zero_goals_still_positive():
    fx = [Fixture("z1", T0, "P", "Q", 0, 0), Fixture("z2", T0 + timedelta(days=1), "Q", "P", 0, 0)]
    h, a = PoissonModel().fit(fx).expected_goals("P", "Q")
    assert h > 0 and a > 0


def test_simulation_deterministic_and_order_independent(model):
    r1 = model.simulate("A", "C", 3000, seed=7)
    assert r1 == model.simulate("A", "C", 3000, seed=7)
    assert r1 != model.simulate("A", "C", 3000, seed=8)
    assert PoissonModel().fit(list(reversed(league()))).simulate("A", "C", 3000, seed=7) == r1
    assert sum(r1.probabilities.values()) == pytest.approx(1.0)
    assert sum(r1.score_frequencies.values()) == pytest.approx(1.0)
    for r in RESULTS:
        p = r1.probabilities[r]
        assert r1.standard_errors[r] == pytest.approx(math.sqrt(p * (1 - p) / 3000))
    exact = model.predict(Fixture("x", T0, "A", "C", 0, 0))
    for r in RESULTS:
        assert abs(r1.probabilities[r] - exact[r]) < 5 * r1.standard_errors[r] + 1e-3


def test_validation_errors(model):
    for kw in ({"n": 0}, {"n": True}, {"max_goals": 0}, {"seed": "s"}):
        args = {"n": 10, "seed": 1, "max_goals": 10, **kw}
        with pytest.raises(FootballError):
            model.simulate("A", "B", **args)
    with pytest.raises(FootballError):
        model.score_matrix("A", "B", max_goals=0)
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(FootballError):
            PoissonModel(smoothing=bad)
    with pytest.raises(FootballError):
        PoissonModel(tol=0)
    with pytest.raises(FootballError):
        PoissonModel().fit([])
    with pytest.raises(FootballError):
        PoissonModel().expected_goals("A", "B")


def test_run_backtest_with_poisson():
    split = ChronologicalSplit.from_fixtures(
        league(), T0 + timedelta(days=24), T0 + timedelta(days=30))
    reports = run_backtest(split, {"poisson": PoissonModel()})
    r = reports["poisson"]
    assert r.n == len(split.test) and r.n > 0
    assert math.isfinite(r.brier) and math.isfinite(r.log_loss)
    assert 0.0 <= r.accuracy <= 1.0
