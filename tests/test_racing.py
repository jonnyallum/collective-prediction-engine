import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    RaceForecast, RaceResult, RacingError, devig_market, evaluate_races, market_overround,
    paired_log_loss_bootstrap, race_brier, race_log_loss, validate_race_probabilities,
)

OFF = datetime(2027, 3, 1, 14, 0, tzinfo=timezone.utc)
CUT = OFF - timedelta(minutes=30)
P = {"A": 0.5, "B": 0.3, "C": 0.2}


def fc(race_id="r1", probs=P, off=OFF, label="model"):
    return RaceForecast(race_id, off, CUT, CUT, probs, label)


def res(race_id="r1", winner="B", status="OFFICIAL", off=OFF):
    return RaceResult(race_id, off, winner, off + timedelta(minutes=5), status)


@pytest.mark.parametrize("bad", [
    {}, [], None, {"": 1.0}, {1: 1.0}, {"A": True, "B": 0.0}, {"A": "0.5", "B": 0.5},
    {"A": float("nan"), "B": 0.5}, {"A": float("inf")}, {"A": -0.1, "B": 1.1},
    {"A": 0.5, "B": 0.4}, {"A": 0.5, "B": 0.5000001},
])
def test_validate_rejects(bad):
    with pytest.raises(RacingError):
        validate_race_probabilities(bad)


def test_validate_returns_float_dict_and_error_is_valueerror():
    out = validate_race_probabilities({"A": 1, "B": 0})
    assert out == {"A": 1.0, "B": 0.0}
    assert all(type(v) is float for v in out.values())
    assert issubclass(RacingError, ValueError)


def test_devig_and_overround():
    odds = {"A": 2.0, "B": 4.0, "C": 4.0}
    assert market_overround(odds) == pytest.approx(0.0)
    odds = {"A": 1.8, "B": 3.6, "C": 5.0}
    total = 1 / 1.8 + 1 / 3.6 + 1 / 5.0
    assert market_overround(odds) == pytest.approx(total - 1)
    out = devig_market(odds)
    assert sum(out.values()) == pytest.approx(1.0)
    assert out["A"] == pytest.approx((1 / 1.8) / total)
    assert out["A"] / out["B"] == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [
    {}, {"A": 1.0, "B": 3.0}, {"A": 0.5}, {"A": True}, {"A": float("inf")},
    {"A": float("nan")}, {"": 2.0}, {"A": "2.0"},
])
def test_odds_rejected(bad):
    with pytest.raises(RacingError):
        devig_market(bad)
    with pytest.raises(RacingError):
        market_overround(bad)


def test_result_validation():
    naive = datetime(2027, 3, 1, 14, 0)
    plus1 = datetime(2027, 3, 1, 14, 0, tzinfo=timezone(timedelta(hours=1)))
    for kwargs in (
        dict(race_id=""), dict(winner=""), dict(off_time=naive), dict(off_time=plus1),
        dict(known_at=naive), dict(known_at=OFF - timedelta(seconds=1)), dict(status="X"),
    ):
        base = dict(race_id="r", off_time=OFF, winner="A", known_at=OFF)
        base.update(kwargs)
        with pytest.raises(RacingError):
            RaceResult(**base)
    assert RaceResult("r", OFF, "A", OFF).status == "OFFICIAL"


def test_forecast_validation_and_immutability():
    naive = datetime(2027, 3, 1, 13, 0)
    for kwargs in (
        dict(race_id=""), dict(model_label=""), dict(cutoff=naive),
        dict(issued_at=CUT - timedelta(seconds=1)), dict(issued_at=OFF + timedelta(seconds=1)),
        dict(probabilities={"A": 0.4}),
    ):
        base = dict(race_id="r", off_time=OFF, cutoff=CUT, issued_at=CUT, probabilities=P)
        base.update(kwargs)
        with pytest.raises(RacingError):
            RaceForecast(**base)
    f = fc()
    assert f.model_label == "model"
    with pytest.raises(TypeError):
        f.probabilities["A"] = 1.0
    with pytest.raises(Exception):
        f.race_id = "x"
    src = dict(P)
    g = fc(probs=src)
    src["A"] = 0.0
    assert g.probabilities["A"] == 0.5


def test_hand_computed_scores():
    assert race_log_loss(P, "B") == pytest.approx(-math.log(0.3))
    assert race_brier(P, "B") == pytest.approx(0.25 + 0.49 + 0.04)
    with pytest.raises(RacingError):
        race_log_loss(P, "Z")
    with pytest.raises(RacingError):
        race_brier(P, "Z")
    with pytest.raises(RacingError):
        race_log_loss({"A": 1.0, "B": 0.0}, "B")


def test_evaluate_hand_computed():
    q = {"A": 0.6, "B": 0.1, "C": 0.3}
    out = evaluate_races([fc("r1"), fc("r2", q)], [res("r1", "B"), res("r2", "A")])
    assert out["n"] == 2 and out["abandoned_count"] == 0
    assert out["mean_log_loss"] == pytest.approx((-math.log(0.3) - math.log(0.6)) / 2)
    assert out["mean_brier"] == pytest.approx((0.78 + (0.16 + 0.01 + 0.09)) / 2)
    assert out["mean_winner_probability"] == pytest.approx(0.45)
    assert out["top_pick_accuracy"] == pytest.approx(0.5)


def test_top_pick_tie_is_miss():
    tie = {"A": 0.4, "B": 0.4, "C": 0.2}
    out = evaluate_races([fc("r1", tie)], [res("r1", "A")])
    assert out["top_pick_accuracy"] == 0.0


def test_abandoned_excluded_and_counted():
    out = evaluate_races([fc("r1"), fc("r2")], [res("r1", "A"), res("r2", "B", "ABANDONED")])
    assert out["n"] == 1 and out["abandoned_count"] == 1
    assert out["mean_log_loss"] == pytest.approx(-math.log(0.5))
    assert out["top_pick_accuracy"] == 1.0


def test_amended_is_scored():
    assert evaluate_races([fc()], [res(status="AMENDED")])["n"] == 1


def test_all_abandoned_gives_none():
    out = evaluate_races([fc()], [res(status="ABANDONED")])
    assert out == {
        "n": 0, "abandoned_count": 1, "mean_log_loss": None, "mean_brier": None,
        "mean_winner_probability": None, "top_pick_accuracy": None,
    }


def test_matching_errors():
    with pytest.raises(RacingError):
        evaluate_races([fc("r1")], [])
    with pytest.raises(RacingError):
        evaluate_races([], [res("r1")])
    with pytest.raises(RacingError):
        evaluate_races([fc("r1"), fc("r1")], [res("r1")])
    with pytest.raises(RacingError):
        evaluate_races([fc("r1")], [res("r1"), res("r1")])
    with pytest.raises(RacingError):
        evaluate_races([fc("r1")], [res("r1", off=OFF + timedelta(hours=1))])
    with pytest.raises(RacingError):
        evaluate_races([fc("r1")], [res("r1", winner="Z")])


def test_runner_order_invariance():
    a = {"A": 0.5, "B": 0.3, "C": 0.2}
    b = {"C": 0.2, "B": 0.3, "A": 0.5}
    r = [res("r1", "C")]
    assert evaluate_races([fc("r1", a)], r) == evaluate_races([fc("r1", b)], r)
    assert race_brier(a, "C") == race_brier(b, "C")


def _races(k=12):
    results, model, base = [], [], []
    for i in range(k):
        rid = f"r{i:02d}"
        results.append(res(rid, "A"))
        pm = 0.5 + 0.02 * (i % 5)
        pb = 0.4 + 0.01 * (i % 3)
        model.append(fc(rid, {"A": pm, "B": 1 - pm}))
        base.append(fc(rid, {"A": pb, "B": 1 - pb}))
    return model, base, results


def test_bootstrap_sign_ci_and_determinism():
    model, base, results = _races()
    out = paired_log_loss_bootstrap(model, base, results, samples=500, seed=3)
    assert out["n"] == 12 and out["samples"] == 500
    expected = sum(
        race_log_loss(m.probabilities, "A") - race_log_loss(b.probabilities, "A")
        for m, b in zip(model, base)
    ) / 12
    assert out["mean_difference"] == pytest.approx(expected)
    assert out["mean_difference"] < 0
    assert out["ci_low"] <= out["mean_difference"] <= out["ci_high"] < 0
    assert out == paired_log_loss_bootstrap(model, base, results, samples=500, seed=3)
    assert out != paired_log_loss_bootstrap(model, base, results, samples=500, seed=4)
    rev = paired_log_loss_bootstrap(model[::-1], base, results[::-1], samples=500, seed=3)
    assert rev == out


def test_bootstrap_constant_difference_and_reversed_sign():
    model, base, results = _races(4)
    same = paired_log_loss_bootstrap(base, base, results, samples=10)
    assert same["mean_difference"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    flipped = paired_log_loss_bootstrap(base, model, results, samples=100)
    assert flipped["mean_difference"] > 0 and flipped["ci_low"] > 0


def test_bootstrap_excludes_abandoned_and_errors():
    model, base, results = _races(4)
    results[0] = res("r00", "A", "ABANDONED")
    assert paired_log_loss_bootstrap(model, base, results, samples=5)["n"] == 3
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model, base, [res(r.race_id, "A", "ABANDONED") for r in model])
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model, base, results, samples=0)
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model, base, results, samples=True)
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model, base[:-1], results)
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model + model[:1], base, results)
    other = base[:-1] + [fc("r03", {"A": 0.3, "Z": 0.7})]
    with pytest.raises(RacingError):
        paired_log_loss_bootstrap(model, other, results)
