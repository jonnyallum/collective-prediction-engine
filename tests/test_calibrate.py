import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    ALPHAS, Fixture, MetricError, RESULTS, ShrinkageCalibrator, log_loss,
    qualify_calibrated_football,
)

L = RESULTS
BASE = {"home": 0.45, "draw": 0.25, "away": 0.30}
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def P(h, d, a):
    return {"home": h, "draw": d, "away": a}


def league(rounds=5):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def test_grid_and_tie_prefers_smaller_alpha():
    assert len(ALPHAS) == 51 and ALPHAS[0] == 0.0 and ALPHAS[-1] == 0.5
    cal = ShrinkageCalibrator(BASE).fit([P(0.45, 0.25, 0.30)] * 10, ["home"] * 10, L)
    assert cal.alpha == 0.0
    again = ShrinkageCalibrator(BASE).fit([P(0.45, 0.25, 0.30)] * 10, ["home"] * 10, L)
    assert again.alpha == cal.alpha and again.validation_log_loss == cal.validation_log_loss


def test_improves_log_loss_on_overconfident_probs():
    preds = [P(0.9, 0.05, 0.05)] * 100
    actuals = ["home"] * 45 + ["draw"] * 25 + ["away"] * 30
    raw = log_loss(preds, actuals, L)
    cal = ShrinkageCalibrator(BASE).fit(preds, actuals, L)
    assert cal.alpha > 0 and cal.validation_log_loss < raw
    assert log_loss([cal.predict_probs(p) for p in preds], actuals, L) == pytest.approx(
        cal.validation_log_loss)
    assert cal.base_rates == BASE


def test_probability_validity_and_errors():
    cal = ShrinkageCalibrator(BASE)
    with pytest.raises(MetricError):
        cal.predict_probs(P(0.5, 0.3, 0.2))  # not fitted
    cal.fit([P(0.9, 0.05, 0.05)] * 20, ["draw"] * 20, L)
    out = cal.predict_probs(P(0.6, 0.3, 0.1))
    assert set(out) == set(L) and sum(out.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in out.values())
    for bad in (P(0.5, 0.5, 0.5), P(-0.1, 0.6, 0.5), {"home": 1.0}):
        with pytest.raises(MetricError):
            cal.predict_probs(bad)
    with pytest.raises(MetricError):
        cal.fit([P(0.3, 0.3, 0.4)], ["home"], L)  # never refit
    with pytest.raises(MetricError):
        ShrinkageCalibrator({"home": 0.5, "draw": 0.2, "away": 0.2})
    with pytest.raises(MetricError):
        ShrinkageCalibrator(BASE).fit([P(0.3, 0.3, 0.4)], ["home"], ("home", "draw"))


def test_calibrated_qualification_structure_and_no_test_leakage(monkeypatch):
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    fitted = []
    orig = ShrinkageCalibrator.fit

    def spy(self, predictions, actuals, labels):
        fitted.append((len(tuple(predictions)), len(tuple(actuals))))
        return orig(self, predictions, actuals, labels)
    monkeypatch.setattr(ShrinkageCalibrator, "fit", spy)

    report = qualify_calibrated_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert fitted == [(s["validation"], s["validation"])] * 2
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "fresh" in report["note"]
    assert set(report["calibrators"]) == {"elo", "poisson"}
    train = [f for f in fx if f.kickoff < vs]
    for c in report["calibrators"].values():
        assert 0.0 <= c["alpha"] <= 0.5
        assert c["base_rates"]["home"] == pytest.approx(
            sum(f.home_goals > f.away_goals for f in train) / len(train))
    assert set(report["models"]) == {"frequency", "elo", "poisson", "elo_calibrated",
                                     "poisson_calibrated"}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    assert set(report["comparisons"]) == {"elo", "poisson", "elo_calibrated", "poisson_calibrated"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"]
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    for name in ("elo", "poisson"):
        assert (report["models"][name + "_calibrated"]["validation"]["log_loss"]
                <= report["models"][name]["validation"]["log_loss"] + 1e-12)
    assert json.loads(json.dumps(report)) == report
