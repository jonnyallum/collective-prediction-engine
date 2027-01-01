import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import RaceForecast, RaceResult, RacingError, fit_market_weight, log_pool  # noqa: E402

OFF = datetime(2027, 3, 1, 14, 0, tzinfo=timezone.utc)
CUT = OFF - timedelta(minutes=30)
ISS = OFF - timedelta(minutes=20)
MODEL = {"A": 0.6, "B": 0.3, "C": 0.1}
MARKET = {"A": 0.2, "B": 0.3, "C": 0.5}


def fc(race_id, probs, cutoff=CUT, issued=ISS, off=OFF):
    return RaceForecast(race_id, off, cutoff, issued, probs)


def res(race_id, winner, status="OFFICIAL", off=OFF):
    return RaceResult(race_id, off, winner, off + timedelta(minutes=5), status)


def races(n, model, market, winner):
    ms = [fc(f"r{i}", model) for i in range(n)]
    ks = [fc(f"r{i}", market) for i in range(n)]
    rs = [res(f"r{i}", winner) for i in range(n)]
    return ms, ks, rs


def test_endpoints_return_inputs():
    assert log_pool(MODEL, MARKET, 0) == MODEL
    assert log_pool(MODEL, MARKET, 1) == MARKET
    assert log_pool(MODEL, MARKET, 0.0) is not MODEL


def test_midpoint_matches_geometric_mean():
    out = log_pool(MODEL, MARKET, 0.5)
    raw = {k: math.sqrt(MODEL[k] * MARKET[k]) for k in MODEL}
    total = sum(raw.values())
    for k in MODEL:
        assert out[k] == pytest.approx(raw[k] / total)


def test_normalizes_and_is_stable_for_tiny_probabilities():
    tiny = {"A": 1e-300, "B": 1e-300, "C": 1.0 - 2e-300}
    out = log_pool(tiny, tiny, 0.37)
    assert math.fsum(out.values()) == pytest.approx(1.0)
    assert all(math.isfinite(v) and v >= 0 for v in out.values())
    assert out["C"] == pytest.approx(1.0)


def test_zero_with_positive_exponent_gives_zero():
    out = log_pool({"A": 0.5, "B": 0.5, "C": 0.0}, {"A": 0.2, "B": 0.3, "C": 0.5}, 0.25)
    assert out["C"] == 0.0
    assert math.fsum(out.values()) == pytest.approx(1.0)
    out = log_pool({"A": 0.5, "B": 0.5, "C": 0.0}, {"A": 0.2, "B": 0.3, "C": 0.5}, 1.0)
    assert out["C"] == 0.5


def test_no_positive_mass_raises():
    with pytest.raises(RacingError):
        log_pool({"A": 1.0, "B": 0.0}, {"A": 0.0, "B": 1.0}, 0.5)


@pytest.mark.parametrize("w", [-0.01, 1.01, float("nan"), float("inf"), True, False, "0.5", None])
def test_bad_weight_rejected(w):
    with pytest.raises(RacingError):
        log_pool(MODEL, MARKET, w)


@pytest.mark.parametrize("model,market", [
    ({}, MARKET),
    (MODEL, {}),
    ({"A": 0.5, "B": 0.4}, MARKET),
    (MODEL, {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0}),
    (MODEL, {"A": 0.2, "B": 0.3, "D": 0.5}),
    (None, MARKET),
])
def test_bad_probabilities_rejected(model, market):
    with pytest.raises(RacingError):
        log_pool(model, market, 0.5)


def test_default_grid_has_21_weights(monkeypatch):
    import cpe.pooling as pooling

    seen = []
    real = pooling.log_pool
    monkeypatch.setattr(pooling, "log_pool", lambda m, k, w: seen.append(w) or real(m, k, w))
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    fit_market_weight(ms, ks, rs)
    assert len(seen) == 21
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert seen[1] == pytest.approx(0.05)


def test_market_dominant_selects_one():
    ms, ks, rs = races(5, {"A": 0.1, "B": 0.9}, {"A": 0.8, "B": 0.2}, "A")
    out = fit_market_weight(ms, ks, rs)
    assert out["market_weight"] == 1.0
    assert out["n"] == 5 and out["abandoned_count"] == 0
    assert out["mean_log_loss"] == pytest.approx(-math.log(0.8))


def test_model_dominant_selects_zero():
    ms, ks, rs = races(5, {"A": 0.8, "B": 0.2}, {"A": 0.1, "B": 0.9}, "A")
    out = fit_market_weight(ms, ks, rs)
    assert out["market_weight"] == 0.0
    assert out["mean_log_loss"] == pytest.approx(-math.log(0.8))


@pytest.mark.parametrize("grid", [[0.0, 1.0], [1.0, 0.0]])
def test_exact_tie_prefers_higher_market_weight(grid):
    same = {"A": 0.7, "B": 0.3}
    ms, ks, rs = races(2, same, same, "A")
    assert fit_market_weight(ms, ks, rs, grid=grid)["market_weight"] == 1.0


def test_abandoned_excluded_and_counted():
    ms = [fc("r1", {"A": 0.1, "B": 0.9}), fc("r2", {"A": 0.5, "B": 0.5})]
    ks = [fc("r1", {"A": 0.8, "B": 0.2}), fc("r2", {"A": 0.5, "B": 0.5})]
    rs = [res("r1", "A"), res("r2", "B", status="ABANDONED")]
    out = fit_market_weight(ms, ks, rs)
    assert (out["n"], out["abandoned_count"], out["market_weight"]) == (1, 1, 1.0)


def test_all_abandoned_raises():
    ms, ks, _ = races(1, MODEL, MARKET, "A")
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, [res("r0", "A", status="ABANDONED")])


def test_zero_probability_winner_weight_is_skipped():
    ms, ks, rs = races(1, {"A": 0.0, "B": 1.0}, {"A": 0.5, "B": 0.5}, "A")
    assert fit_market_weight(ms, ks, rs)["market_weight"] == 1.0


def test_winner_impossible_under_all_weights_raises():
    ms, ks, rs = races(1, {"A": 0.0, "B": 1.0}, {"A": 0.0, "B": 1.0}, "A")
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)


def test_unknown_winner_raises():
    ms, ks, rs = races(1, MODEL, MARKET, "Z")
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)


def test_cutoff_mismatch():
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    ks = [fc("r0", MARKET, cutoff=CUT - timedelta(minutes=1))]
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)


def test_issued_at_mismatch():
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    ks = [fc("r0", MARKET, issued=ISS + timedelta(minutes=1))]
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)


def test_off_time_mismatch():
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    later = OFF + timedelta(hours=1)
    ks = [fc("r0", MARKET, off=later)]
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)
    with pytest.raises(RacingError):
        fit_market_weight(ms, [fc("r0", MARKET)], [res("r0", "A", off=later)])


def test_runner_set_mismatch():
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    ks = [fc("r0", {"A": 0.5, "B": 0.5})]
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs)


def test_race_id_mismatch_missing_and_duplicate():
    ms, ks, rs = races(2, MODEL, MARKET, "A")
    with pytest.raises(RacingError):
        fit_market_weight(ms, [fc("x", MARKET), fc("r1", MARKET)], rs)
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks[:1], rs)
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs[:1])
    with pytest.raises(RacingError):
        fit_market_weight(ms + ms[:1], ks, rs)
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks + ks[:1], rs)
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs + rs[:1])


def test_non_forecast_objects_rejected():
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    with pytest.raises(RacingError):
        fit_market_weight([object()], ks, rs)


def test_custom_grid():
    ms, ks, rs = races(3, {"A": 0.8, "B": 0.2}, {"A": 0.1, "B": 0.9}, "A")
    out = fit_market_weight(ms, ks, rs, grid=(0.25, 0.5))
    assert out["market_weight"] == 0.25


@pytest.mark.parametrize("grid", [
    [], (), [0.5, 0.5], [0.5, 0.5000], [-0.1], [1.1], [float("nan")], [float("inf")],
    [True], [0.5, False], ["0.5"], [None], "0.5", 0.5, 5,
])
def test_bad_grid_rejected(grid):
    ms, ks, rs = races(1, MODEL, MARKET, "A")
    with pytest.raises(RacingError):
        fit_market_weight(ms, ks, rs, grid=grid)
