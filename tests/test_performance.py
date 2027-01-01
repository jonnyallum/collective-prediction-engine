import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    PerformanceError,
    cost_adjusted_returns,
    cost_stress,
    equity_curve,
    performance_metrics,
    validate_returns,
)

R = [0.1, -0.2, 0.25]
KEYS = [
    "n_periods", "total_return", "annualized_return", "annualized_volatility",
    "sharpe_ratio", "max_drawdown", "calmar_ratio",
]


@pytest.mark.parametrize(
    "bad",
    ["0.1", b"01", 5, None, [], (), [0.1, float("nan")], [float("inf")], [True],
     [-1.0], [-1.5], ["0.1"], [None], [10 ** 400]],
)
def test_validate_returns_rejects(bad):
    with pytest.raises(PerformanceError):
        validate_returns(bad)


def test_performance_error_is_value_error():
    assert issubclass(PerformanceError, ValueError)


def test_validate_returns_preserves_order_and_accepts_iterables():
    assert validate_returns(iter([0.2, -0.5, 0])) == (0.2, -0.5, 0.0)
    assert validate_returns((1, 2)) == (1.0, 2.0)


def test_equity_curve():
    curve = equity_curve(R)
    assert len(curve) == 4
    assert curve[0] == 1.0
    assert curve == pytest.approx((1.0, 1.1, 0.88, 1.1))
    assert equity_curve([0.5], initial=200) == pytest.approx((200.0, 300.0))


@pytest.mark.parametrize("initial", [0, -1.0, float("nan"), float("inf"), True, "1"])
def test_equity_curve_bad_initial(initial):
    with pytest.raises(PerformanceError):
        equity_curve(R, initial=initial)


def test_metrics_hand_computed():
    m = performance_metrics(R)
    assert list(m) == KEYS
    sd = math.sqrt(0.0525)
    assert m["n_periods"] == 3
    assert m["total_return"] == pytest.approx(0.1)
    assert m["annualized_return"] == pytest.approx(1.1 ** (252 / 3) - 1)
    assert m["annualized_volatility"] == pytest.approx(sd * math.sqrt(252))
    assert m["sharpe_ratio"] == pytest.approx((0.05 / sd) * math.sqrt(252))
    assert m["max_drawdown"] == pytest.approx(0.2)
    assert m["calmar_ratio"] == pytest.approx(m["annualized_return"] / 0.2)


def test_metrics_risk_free_and_periods():
    m = performance_metrics(R, periods_per_year=12, risk_free_per_period=0.01)
    sd = math.sqrt(0.0525)
    assert m["sharpe_ratio"] == pytest.approx((0.04 / sd) * math.sqrt(12))
    assert m["annualized_return"] == pytest.approx(1.1 ** 4 - 1)


@pytest.mark.parametrize("ppy", [0, -252, float("nan"), float("inf"), True, "252"])
def test_metrics_bad_periods(ppy):
    with pytest.raises(PerformanceError):
        performance_metrics(R, periods_per_year=ppy)


@pytest.mark.parametrize("rf", [float("nan"), float("inf"), False, "0"])
def test_metrics_bad_risk_free(rf):
    with pytest.raises(PerformanceError):
        performance_metrics(R, risk_free_per_period=rf)


def test_drawdown_includes_initial_peak():
    m = performance_metrics([-0.3, 0.1])
    assert m["max_drawdown"] == pytest.approx(0.3)


def test_drawdown_monotonic_and_calmar_none():
    m = performance_metrics([0.01, 0.02, 0.03])
    assert m["max_drawdown"] == 0.0
    assert m["calmar_ratio"] is None


def test_drawdown_deepest_of_several():
    m = performance_metrics([0.5, -0.1, 0.2, -0.5])
    curve = equity_curve([0.5, -0.1, 0.2, -0.5])
    assert m["max_drawdown"] == pytest.approx((curve[3] - curve[4]) / curve[3])


def test_single_period_returns_none_fields():
    m = performance_metrics([0.05])
    assert m["n_periods"] == 1
    assert m["total_return"] == pytest.approx(0.05)
    assert m["annualized_return"] == pytest.approx(1.05 ** 252 - 1)
    assert m["annualized_volatility"] is None
    assert m["sharpe_ratio"] is None
    assert m["max_drawdown"] == 0.0
    assert m["calmar_ratio"] is None


def test_zero_volatility_sharpe_none():
    m = performance_metrics([0.01, 0.01, 0.01])
    assert m["annualized_volatility"] == 0.0
    assert m["sharpe_ratio"] is None


def test_cost_adjusted_formula_and_no_mutation():
    r, t = [0.01, 0.02, -0.01], [1.0, 0.5, 0.0]
    out = cost_adjusted_returns(r, t, 10)
    assert isinstance(out, tuple)
    assert out == pytest.approx((0.01 - 0.001, 0.02 - 0.0005, -0.01))
    assert r == [0.01, 0.02, -0.01]
    assert t == [1.0, 0.5, 0.0]
    assert cost_adjusted_returns(r, t, 0) == tuple(r)


def test_cost_adjusted_validation():
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([0.01, 0.02], [1.0], 5)
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([0.01], [-0.1], 5)
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([0.01], [float("nan")], 5)
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([0.01], [True], 5)
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([0.01], "1", 5)
    for bad in (-1.0, float("inf"), True, "5"):
        with pytest.raises(PerformanceError):
            cost_adjusted_returns([0.01], [1.0], bad)


def test_cost_adjusted_must_stay_above_minus_one():
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([-0.5], [1.0], 5000)
    with pytest.raises(PerformanceError):
        cost_adjusted_returns([-0.5], [1.0], 10000)
    assert cost_adjusted_returns([-0.5], [1.0], 4999) == pytest.approx((-0.9999,))


def test_cost_stress_order_and_content():
    r, t = [0.01, -0.02, 0.015], [1.0, 1.0, 0.5]
    rows = cost_stress(r, t, cost_bps_levels=[25, 0, 10])
    assert [row["cost_bps"] for row in rows] == [25.0, 0.0, 10.0]
    assert isinstance(rows, tuple)
    for row in rows:
        assert list(row) == ["cost_bps"] + KEYS
        expected = performance_metrics(cost_adjusted_returns(r, t, row["cost_bps"]))
        assert {k: row[k] for k in KEYS} == expected
    assert rows[1]["total_return"] == pytest.approx(performance_metrics(r)["total_return"])
    assert rows[0]["total_return"] < rows[2]["total_return"] < rows[1]["total_return"]


def test_cost_stress_defaults():
    rows = cost_stress([0.01, 0.02], [1.0, 1.0])
    assert [row["cost_bps"] for row in rows] == [0.0, 5.0, 10.0, 25.0, 50.0]


def test_cost_stress_passes_params():
    rows = cost_stress(R, [0.0, 0.0, 0.0], [0.0], periods_per_year=12, risk_free_per_period=0.01)
    assert rows[0]["sharpe_ratio"] == performance_metrics(R, 12, 0.01)["sharpe_ratio"]


@pytest.mark.parametrize(
    "levels",
    [[], (), "5", b"5", 5, [1.0, 1.0], [1, 1.0], [-1.0], [float("nan")],
     [float("inf")], [True], ["5"]],
)
def test_cost_stress_bad_levels(levels):
    with pytest.raises(PerformanceError):
        cost_stress([0.01, 0.02], [1.0, 1.0], levels)


def test_cost_stress_bad_series():
    with pytest.raises(PerformanceError):
        cost_stress([0.01, 0.02], [1.0])
    with pytest.raises(PerformanceError):
        cost_stress([], [])
    with pytest.raises(PerformanceError):
        cost_stress([-0.5], [1.0], [10000.0])


def test_cost_stress_short_series():
    rows = cost_stress([0.01], [1.0], [0.0, 10.0])
    assert all(row["annualized_volatility"] is None for row in rows)
    assert all(row["sharpe_ratio"] is None for row in rows)
