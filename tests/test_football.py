import math
import sys
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    RESULTS, ChronologicalSplit, EloModel, Fixture, FootballError,
    FrequencyBaseline, MetricError, SplitLeakageError, brier_score, evaluate,
    expected_calibration_error, log_loss, reliability_bins, result_from_goals,
    result_of, run_backtest, validate_probabilities,
)
from cpe.metrics import accuracy  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
AB = ("a", "b")


def fx(i, day, hg, ag, home="X", away="Y"):
    return Fixture(f"f{i}", T0 + timedelta(days=day), home, away, hg, ag)


def season():
    return [fx(1, 0, 2, 0), fx(2, 1, 1, 1, "Y", "Z"), fx(3, 2, 0, 1, "Z", "X"),
            fx(4, 3, 3, 0), fx(5, 4, 1, 1, "Y", "X"), fx(6, 5, 0, 2, "X", "Z")]


# --- metrics ---------------------------------------------------------------

def test_metric_exactness():
    preds = [{"a": 0.7, "b": 0.3}, {"a": 0.4, "b": 0.6}]
    acts = ["a", "a"]
    assert brier_score(preds, acts, AB) == pytest.approx((0.18 + 0.72) / 2)
    assert log_loss(preds, acts, AB) == pytest.approx(-(math.log(0.7) + math.log(0.4)) / 2)
    assert accuracy(preds, acts, AB) == 0.5
    assert brier_score([{"a": 1, "b": 0}], ["a"], AB) == 0.0


def test_reliability_and_ece():
    preds = [{"a": 0.7, "b": 0.3}, {"a": 0.4, "b": 0.6}]
    bins = reliability_bins(preds, ["a", "a"], AB, n_bins=10)
    assert len(bins) == 10 and sum(b.n for b in bins) == 2
    assert bins[6].n == 1 and bins[6].mean_confidence == 0.6 and bins[6].accuracy == 0.0
    assert bins[7].n == 1 and bins[7].accuracy == 1.0
    assert expected_calibration_error(preds, ["a", "a"], AB) == pytest.approx((0.6 + 0.3) / 2)
    rep = evaluate(preds, ["a", "a"], AB)
    assert rep.n == 2 and rep.ece == pytest.approx(0.45)
    with pytest.raises(FrozenInstanceError):
        rep.n = 3
    assert expected_calibration_error([{"a": 1.0, "b": 0.0}], ["a"], AB) == 0.0


@pytest.mark.parametrize("bad", [
    {"a": 0.5, "b": 0.6}, {"a": -0.1, "b": 1.1}, {"a": float("nan"), "b": 1.0},
    {"a": float("inf"), "b": 0.0}, {"a": 1.0}, {"a": 0.5, "b": 0.5, "c": 0.0},
    {"a": True, "b": 0.0}, {"a": "0.5", "b": 0.5},
])
def test_invalid_probabilities(bad):
    with pytest.raises(MetricError):
        validate_probabilities(bad, AB)


def test_metric_input_validation():
    ok = {"a": 0.5, "b": 0.5}
    for args in (([], [], AB), ([ok], [], AB), ([ok], ["z"], AB)):
        with pytest.raises(MetricError):
            brier_score(*args)
    with pytest.raises(MetricError):
        reliability_bins([ok], ["a"], AB, n_bins=0)


# --- fixtures and split ----------------------------------------------------

def test_results_and_fixture_validation():
    assert [result_from_goals(2, 1), result_from_goals(1, 1), result_from_goals(0, 3)] == list(RESULTS)
    assert result_of(fx(1, 0, 0, 0)) == "draw"
    with pytest.raises(FootballError):
        Fixture("f", datetime(2026, 1, 1), "X", "Y", 1, 0)
    with pytest.raises(FootballError):
        Fixture("f", T0, "X", "Y", -1, 0)
    with pytest.raises(FootballError):
        Fixture("f", T0, "X", "Y", 1.0, 0)
    with pytest.raises(FootballError):
        Fixture("f", T0, "X", "X", 1, 0)
    with pytest.raises(FrozenInstanceError):
        fx(1, 0, 1, 0).home_goals = 5


def test_split_boundaries_and_leakage():
    vs, ts = T0 + timedelta(days=3), T0 + timedelta(days=5)
    s = ChronologicalSplit.from_fixtures(reversed(season()), vs, ts)
    assert [f.fixture_id for f in s.train] == ["f1", "f2", "f3"]
    assert [f.fixture_id for f in s.validation] == ["f4", "f5"]
    assert [f.fixture_id for f in s.test] == ["f6"]
    f = season()
    for train, val, test in (
        (f[:4], f[4:5], f[5:]),        # train at validation boundary
        (f[:3], f[3:6], f[5:]),        # validation at test boundary, duplicate id
        (f[:3], f[3:5], f[3:4] + f[5:]),  # test before boundary + duplicate
        (f[:3], f[3:5], f[4:5]),       # test fixture before test boundary
    ):
        with pytest.raises(SplitLeakageError):
            ChronologicalSplit(train, val, test, vs, ts)
    with pytest.raises(SplitLeakageError):
        ChronologicalSplit(f[:3], f[3:5], f[5:], ts, vs)


# --- models ----------------------------------------------------------------

def test_frequency_baseline():
    p = FrequencyBaseline(smoothing=0).fit(season()[:5]).predict()
    assert p["home"] == pytest.approx(2 / 5) and p["draw"] == pytest.approx(2 / 5)
    assert p["away"] == pytest.approx(1 / 5)
    smooth = FrequencyBaseline(smoothing=1).fit(season()[:5]).predict()
    assert smooth["home"] == pytest.approx(3 / 8) and sum(smooth.values()) == pytest.approx(1)
    assert FrequencyBaseline(smoothing=2).predict()["draw"] == pytest.approx(1 / 3)
    with pytest.raises(FootballError):
        FrequencyBaseline(smoothing=0).predict()
    with pytest.raises(FootballError):
        FrequencyBaseline(smoothing=-1)


def test_elo_expected_score_update_and_mapping():
    m = EloModel(home_advantage=0.0, k_factor=20.0)
    assert m.expected_score("X", "Y") == 0.5
    m.update(fx(1, 0, 2, 0))
    assert m.rating("X") == 1510.0 and m.rating("Y") == 1490.0 and m.rating("Z") == 1500.0
    p = m.predict(fx(9, 9, 0, 0))
    assert math.fsum(p.values()) == pytest.approx(1.0) and all(v >= 0 for v in p.values())
    assert p["home"] + p["draw"] / 2 == pytest.approx(m.expected_score("X", "Y"))
    assert p["home"] > p["away"]


def test_elo_deterministic_and_update_order():
    a = EloModel().fit(season())
    b = EloModel().fit(reversed(season()))
    assert a.ratings == b.ratings
    assert EloModel().fit(season()).ratings == a.ratings
    m = EloModel()
    m.update(fx(1, 2, 1, 0))
    with pytest.raises(FootballError):
        m.update(fx(2, 1, 1, 0))
    with pytest.raises(FootballError):
        m.update(fx(1, 3, 1, 0))
    # order matters: different chronology yields different ratings
    swapped = [fx(1, 0, 2, 0), fx(2, 1, 0, 3)]
    alt = [fx(1, 1, 2, 0), fx(2, 0, 0, 3)]
    assert EloModel().fit(swapped).ratings != EloModel().fit(alt).ratings


def test_elo_no_future_result_leakage():
    m = EloModel().fit(season()[:3])
    before = dict(m.ratings)
    p1 = m.predict(fx(7, 10, 5, 0))
    p2 = m.predict(fx(7, 10, 0, 5))
    assert p1 == p2 and m.ratings == before


# --- backtest --------------------------------------------------------------

def test_backtest_fits_train_only_and_is_deterministic():
    vs, ts = T0 + timedelta(days=4), T0 + timedelta(days=5)
    split = ChronologicalSplit.from_fixtures(season(), vs, ts)
    r = run_backtest(split)
    assert set(r) == {"frequency", "elo"}
    train_only = FrequencyBaseline().fit(split.train).predict()
    expected = brier_score([train_only], ["away"], RESULTS)
    assert r["frequency"].brier == pytest.approx(expected)
    assert r["frequency"].n == 1 and r["elo"].n == 1
    assert len(r["elo"].reliability) == 10
    assert run_backtest(split) == r
    # changing the test result must not change the frequency prediction
    alt = ChronologicalSplit.from_fixtures(season()[:5] + [fx(6, 5, 2, 0, "X", "Z")], vs, ts)
    assert run_backtest(alt)["frequency"].log_loss != r["frequency"].log_loss
    assert FrequencyBaseline().fit(alt.train).predict() == train_only


def test_backtest_rejects_empty_and_leaky_splits():
    vs, ts = T0 + timedelta(days=3), T0 + timedelta(days=5)
    with pytest.raises(FootballError):
        run_backtest(ChronologicalSplit.from_fixtures(season()[:3], vs, ts))
    with pytest.raises(SplitLeakageError):
        run_backtest(ChronologicalSplit(season()[:4], [], season()[5:], vs, ts))
