import math
import sys
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    RESULTS, ChronologicalSplit, EloModel, Fixture, FootballError,
    FrequencyBaseline, MetricError, SplitLeakageError, evaluate,
    result_from_goals, run_backtest, validate_probs,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
VAL, TEST = T0 + timedelta(days=10), T0 + timedelta(days=20)


def fx(i, day, h, a, hg, ag):
    return Fixture(f"f{i}", T0 + timedelta(days=day), h, a, hg, ag)


TRAIN = (fx(1, 0, "A", "B", 2, 0), fx(2, 1, "C", "A", 1, 1),
         fx(3, 2, "B", "C", 0, 1), fx(4, 3, "A", "C", 3, 1))
VALS = (fx(5, 10, "B", "A", 0, 0),)
TESTS = (fx(6, 20, "A", "B", 1, 0), fx(7, 21, "C", "B", 0, 2), fx(8, 22, "A", "C", 1, 1))


def P(h, d, a):
    return {"home": h, "draw": d, "away": a}


def test_metrics_exact():
    r = evaluate([P(.5, .3, .2), P(.2, .3, .5)], ["home", "draw"], RESULTS)
    assert r.n == 2
    assert r.brier == pytest.approx((.38 + .78) / 2)
    assert r.log_loss == pytest.approx(-(math.log(.5) + math.log(.3)) / 2)
    assert r.accuracy == 0.5
    assert r.ece == pytest.approx(0.0)
    (b,) = [b for b in r.reliability if b.n]
    assert (b.n, b.mean_confidence, b.accuracy) == (2, 0.5, 0.5)
    assert len(r.reliability) == 10
    with pytest.raises(FrozenInstanceError):
        r.n = 3


def test_metrics_calibration_and_extremes():
    r = evaluate([P(.8, .1, .1)], ["away"], RESULTS)
    assert r.brier == pytest.approx(.64 + .01 + .81)
    assert r.accuracy == 0.0 and r.ece == pytest.approx(0.8)
    perfect = evaluate([P(1, 0, 0)], ["home"], RESULTS)
    assert perfect.brier == 0 and perfect.log_loss == 0 and perfect.ece == 0
    assert perfect.reliability[-1].n == 1
    assert math.isfinite(evaluate([P(1, 0, 0)], ["draw"], RESULTS).log_loss)


@pytest.mark.parametrize("bad", [
    P(-.1, .6, .5), P(float("nan"), .5, .5), P(float("inf"), 0, 0),
    P(.5, .3, .3), {"home": .5, "draw": .5}, P(True, 0, 0), "x",
])
def test_metrics_reject_invalid_probs(bad):
    with pytest.raises(MetricError):
        validate_probs(bad, RESULTS)


def test_metrics_reject_invalid_inputs():
    with pytest.raises(MetricError):
        evaluate([], [], RESULTS)
    with pytest.raises(MetricError):
        evaluate([P(1, 0, 0)], ["nope"], RESULTS)
    with pytest.raises(MetricError):
        evaluate([P(1, 0, 0)], [], RESULTS)
    with pytest.raises(MetricError):
        evaluate([P(1, 0, 0)], ["home"], RESULTS, n_bins=0)


def test_fixture_validation_and_result():
    assert [result_from_goals(*g) for g in ((2, 1), (1, 1), (0, 3))] == ["home", "draw", "away"]
    f = TRAIN[0]
    with pytest.raises(FrozenInstanceError):
        f.home_goals = 9
    for kw in ({"kickoff": datetime(2026, 1, 1)}, {"home_goals": -1}, {"away_goals": True},
               {"home_goals": 1.0}, {"away_team": "A"}, {"fixture_id": " "}):
        with pytest.raises(FootballError):
            replace(f, **kw)


def test_split_partitions_and_rejects_leakage():
    s = ChronologicalSplit.from_fixtures(TRAIN + VALS + TESTS, VAL, TEST)
    assert (s.train, s.val, s.test) == (TRAIN, VALS, TESTS)
    s = ChronologicalSplit(TRAIN[::-1], VALS, TESTS[::-1], VAL, TEST)
    assert s.train == TRAIN and s.test == TESTS
    at_val = fx(9, 10, "A", "B", 1, 0)
    at_test = fx(10, 20, "A", "B", 1, 0)
    before_test = fx(11, 19, "A", "B", 1, 0)
    for args in ((TRAIN + (at_val,), VALS, TESTS, VAL, TEST),
                 (TRAIN + (at_test,), VALS, TESTS, VAL, TEST),
                 (TRAIN, VALS + (at_test,), TESTS, VAL, TEST),
                 (TRAIN, VALS + (fx(12, 25, "A", "B", 0, 0),), TESTS, VAL, TEST),
                 (TRAIN, VALS, TESTS + (before_test,), VAL, TEST),
                 (TRAIN, VALS, TESTS, TEST, VAL),
                 (TRAIN, VALS, TESTS, VAL, VAL),
                 (TRAIN, VALS, TESTS + (replace(TRAIN[0], kickoff=TEST),), VAL, TEST)):
        with pytest.raises(SplitLeakageError):
            ChronologicalSplit(*args)
    assert ChronologicalSplit(TRAIN, VALS, TESTS + (at_test,), VAL, TEST)


def test_frequency_baseline():
    m = FrequencyBaseline(smoothing=0).fit(TRAIN)
    assert dict(m.predict(TESTS[0])) == P(.5, .25, .25)
    m = FrequencyBaseline(smoothing=1).fit(TRAIN)
    p = m.predict(TESTS[0])
    assert p["home"] == pytest.approx(3 / 7) and p["draw"] == pytest.approx(2 / 7)
    assert sum(p.values()) == pytest.approx(1)
    assert dict(FrequencyBaseline(1).fit([]).predict(TESTS[0])) == pytest.approx(
        P(1 / 3, 1 / 3, 1 / 3))
    with pytest.raises(FootballError):
        FrequencyBaseline(0).fit([])
    with pytest.raises(FootballError):
        FrequencyBaseline(-1)
    with pytest.raises(FootballError):
        FrequencyBaseline().predict(TESTS[0])


def test_elo_mapping_and_update():
    m = EloModel(home_advantage=0, k_factor=20, draw_max=0.3)
    assert m.expected_score("A", "B") == 0.5
    assert dict(m.predict(TESTS[0])) == pytest.approx(P(.35, .3, .35))
    m.update(TRAIN[0])
    assert dict(m.ratings) == {"A": 1510.0, "B": 1490.0}
    p = EloModel().fit(TRAIN).predict(TESTS[0])
    assert sum(p.values()) == pytest.approx(1) and min(p.values()) >= 0
    with pytest.raises(FootballError):
        EloModel(draw_max=0.6)


def test_elo_deterministic_and_chronological():
    a = EloModel().fit(TRAIN)
    assert dict(a.ratings) == dict(EloModel().fit(TRAIN[::-1]).ratings)
    assert dict(a.ratings) == dict(EloModel().fit(TRAIN).ratings)
    m = EloModel()
    m.update(TRAIN[1])
    with pytest.raises(SplitLeakageError):
        m.update(TRAIN[0])
    before = dict(a.ratings)
    same = a.predict(TESTS[0])
    assert dict(a.predict(replace(TESTS[0], home_goals=9))) == dict(same)
    assert dict(a.ratings) == before


def test_backtest():
    res = run_backtest(TRAIN, VALS, TESTS, VAL, TEST)
    assert set(res) == {"frequency", "elo"}
    assert all(r.n == 3 for r in res.values())
    freq = FrequencyBaseline().fit(TRAIN).predict(TESTS[0])
    assert res["frequency"] == evaluate([freq] * 3, ["home", "away", "draw"], RESULTS)
    elo = EloModel().fit(TRAIN)
    assert res["elo"] == evaluate([elo.predict(f) for f in TESTS],
                                  ["home", "away", "draw"], RESULTS)
    # validation results do not influence scores
    alt = run_backtest(TRAIN, (replace(VALS[0], home_goals=5),), TESTS, VAL, TEST)
    assert alt == res
    with pytest.raises(TypeError):
        res["x"] = 1


def test_backtest_fits_on_train_only_and_rejects_leakage():
    class Spy:
        def fit(self, fixtures):
            self.seen = tuple(f.fixture_id for f in fixtures)

        def predict(self, fixture):
            return P(1 / 3, 1 / 3, 1 / 3)

    spy = Spy()
    run_backtest(TRAIN[::-1], VALS, TESTS, VAL, TEST, models={"spy": spy})
    assert spy.seen == ("f1", "f2", "f3", "f4")
    with pytest.raises(SplitLeakageError):
        run_backtest(TRAIN + VALS, VALS, TESTS, VAL, TEST)
    with pytest.raises(SplitLeakageError):
        run_backtest(TRAIN, VALS, TESTS, VAL, VAL)
    with pytest.raises(SplitLeakageError):
        run_backtest(TRAIN, VALS + (TESTS[0],), TESTS[1:], VAL, TEST)
    with pytest.raises(SplitLeakageError):
        run_backtest(TRAIN + (TESTS[0],), VALS, TESTS[1:], VAL, TEST)
