"""CPE-09 cost-aware return-series metrics (stdlib only, advisory accounting)."""
from __future__ import annotations

import math
import numbers
import statistics
from typing import Iterable

__all__ = [
    "PerformanceError",
    "cost_adjusted_returns",
    "cost_stress",
    "equity_curve",
    "performance_metrics",
    "validate_returns",
]


class PerformanceError(ValueError):
    pass


def _finite_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise PerformanceError(f"{name} must be a finite non-bool real number")
    try:
        ok = math.isfinite(value)
        out = float(value)
    except OverflowError:
        ok = False
    if not ok or not math.isfinite(out):
        raise PerformanceError(f"{name} must be finite")
    return out


def _as_tuple(values, name: str) -> tuple:
    if isinstance(values, (str, bytes, bytearray)):
        raise PerformanceError(f"{name} must not be a string or bytes")
    try:
        return tuple(values)
    except TypeError:
        raise PerformanceError(f"{name} must be an iterable of numbers") from None


def validate_returns(returns: Iterable[float]) -> tuple[float, ...]:
    items = _as_tuple(returns, "returns")
    if not items:
        raise PerformanceError("returns must be non-empty")
    out = tuple(_finite_real(r, f"returns[{i}]") for i, r in enumerate(items))
    for i, r in enumerate(out):
        if r <= -1.0:
            raise PerformanceError(f"returns[{i}] must be > -1")
    return out


def equity_curve(returns: Iterable[float], initial: float = 1.0) -> tuple[float, ...]:
    rs = validate_returns(returns)
    start = _finite_real(initial, "initial")
    if start <= 0:
        raise PerformanceError("initial must be > 0")
    curve = [start]
    for r in rs:
        curve.append(curve[-1] * (1.0 + r))
    return tuple(curve)


def _max_drawdown(curve: tuple[float, ...]) -> float:
    peak = curve[0]
    worst = 0.0
    for v in curve:
        if v > peak:
            peak = v
        elif peak > 0:
            worst = max(worst, (peak - v) / peak)
    return min(max(worst, 0.0), 1.0)


def performance_metrics(
    returns: Iterable[float],
    periods_per_year: float = 252,
    risk_free_per_period: float = 0.0,
) -> dict:
    rs = validate_returns(returns)
    ppy = _finite_real(periods_per_year, "periods_per_year")
    if ppy <= 0:
        raise PerformanceError("periods_per_year must be > 0")
    rf = _finite_real(risk_free_per_period, "risk_free_per_period")
    n = len(rs)

    total = math.prod(1.0 + r for r in rs) - 1.0
    base = 1.0 + total
    annualized = None
    if base > 0:
        try:
            annualized = base ** (ppy / n) - 1.0
        except OverflowError:
            raise PerformanceError("annualized return overflows") from None

    vol = sharpe = None
    if n >= 2:
        sd = statistics.stdev(rs)
        vol = sd * math.sqrt(ppy)
        if sd != 0:
            sharpe = ((statistics.mean(rs) - rf) / sd) * math.sqrt(ppy)

    max_dd = _max_drawdown(equity_curve(rs))
    calmar = annualized / max_dd if max_dd > 0 and annualized is not None else None

    return {
        "n_periods": n,
        "total_return": total,
        "annualized_return": annualized,
        "annualized_volatility": vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
    }


def cost_adjusted_returns(
    returns: Iterable[float], turnover: Iterable[float], cost_bps: float
) -> tuple[float, ...]:
    rs = validate_returns(returns)
    ts = _as_tuple(turnover, "turnover")
    if len(ts) != len(rs):
        raise PerformanceError("turnover must have the same length as returns")
    tv = tuple(_finite_real(t, f"turnover[{i}]") for i, t in enumerate(ts))
    if any(t < 0 for t in tv):
        raise PerformanceError("turnover must be >= 0")
    bps = _finite_real(cost_bps, "cost_bps")
    if bps < 0:
        raise PerformanceError("cost_bps must be >= 0")
    out = tuple(r - t * bps / 10000.0 for r, t in zip(rs, tv))
    for i, a in enumerate(out):
        if not math.isfinite(a) or a <= -1.0:
            raise PerformanceError(f"cost-adjusted return at index {i} must be > -1")
    return out


def cost_stress(
    returns: Iterable[float],
    turnover: Iterable[float],
    cost_bps_levels: Iterable[float] = (0.0, 5.0, 10.0, 25.0, 50.0),
    periods_per_year: float = 252,
    risk_free_per_period: float = 0.0,
) -> tuple[dict, ...]:
    rs = validate_returns(returns)
    ts = _as_tuple(turnover, "turnover")
    raw = _as_tuple(cost_bps_levels, "cost_bps_levels")
    if not raw:
        raise PerformanceError("cost_bps_levels must be non-empty")
    levels = []
    for i, lv in enumerate(raw):
        v = _finite_real(lv, f"cost_bps_levels[{i}]")
        if v < 0:
            raise PerformanceError("cost_bps levels must be >= 0")
        levels.append(v)
    if len(set(levels)) != len(levels):
        raise PerformanceError("cost_bps levels must be unique")
    rows = []
    for lv in levels:
        adjusted = cost_adjusted_returns(rs, ts, lv)
        row = {"cost_bps": lv}
        row.update(performance_metrics(adjusted, periods_per_year, risk_free_per_period))
        rows.append(row)
    return tuple(rows)
