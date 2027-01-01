import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    CalibrationError, Fixture, MetricError, RESULTS, ShrinkageCalibrator, log_loss,
    qualify_calibrated_football,
)

L = RESULTS
BASE = {"home": 0.45, "draw": 0.25, "away": 0.30}
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def P(h, d, a):
    return {"home": h, "draw": d, "away": a}


def overconfident():
    preds = [P(0.9, 0.05, 0.05)] * 100
    actuals = ["home"] * 50 + ["draw"] * 25 + ["away"] * 25
    return preds, actuals


def test_grid_and_validation():
    cal = ShrinkageCalibrator(BASE)
    assert len(cal.alphas) == 51 and cal.alphas[0] == 0.0 and cal.alphas[-1] == 0.5
    assert cal.alpha is None and cal.base_rates == BASE
    with pytest.raises(CalibrationError):
        cal.predict_probs(P(0.5, 0.3, 0.2))
    with pytest.raises(CalibrationError):
        ShrinkageCalibrator(BASE, alphas=[])
    with pytest.raises(CalibrationError):
        ShrinkageCalibrator(BASE, alphas=[0.1, 1.5])
    with pytest.raises(CalibrationError):
        ShrinkageCalibrator(P(0.5, 0.5, 0.5))
    with pytest.raises(CalibrationError):
        ShrinkageCalibrator(BASE).fit([P(0.5, 0.3, 0.2)], ["home"], ("home", "draw"))


def test_tie_selects_smaller_alpha():
    dyadic = P(0.5, 0.25, 0.25)  # blends are exact in binary floats, so every alpha ties
    cal = ShrinkageCalibrator(dyadic, alphas=[0.5, 0.25, 0.0]).fit([dyadic] * 10, ["home"] * 10, L)
    assert cal.alpha == 0.0
    a = ShrinkageCalibrator(BASE).fit([P(0.6, 0.2, 0.2)] * 5, ["home"] * 5, L)
    b = ShrinkageCalibrator(BASE).fit([P(0.6, 0.2, 0.2)] * 5, ["home"] * 5, L)
    assert (a.alpha, a.validation_log_loss) == (b.alpha, b.validation_log_loss)


def test_improves_log_loss_on_overconfident_probs():
    preds, actuals = overconfident()
    cal = ShrinkageCalibrator(BASE).fit(preds, actuals, L)
    assert cal.alpha > 0
    after = [cal.predict_probs(p) for p in preds]
    assert log_loss(after, actuals, L) < log_loss(preds, actuals, L)
    assert cal.validation_log_loss == pytest.approx(log_loss(after, actuals, L))


def test_predict_probs_validity():
    preds, actuals = overconfident()
    cal = ShrinkageCalibrator(BASE).fit(preds, actuals, L)
    out = cal.predict_probs(P(0.7, 0.2, 0.1))
    assert set(out) == set(L) and all(v >= 0 for v in out.values())
    assert sum(out.values()) == pytest.approx(1.0)
    with pytest.raises(MetricError):
        cal.predict_probs(P(0.7, 0.7, 0.1))
    with pytest.raises(MetricError):
        cal.predict_probs({"home": 1.0})


def league(rounds=5):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def test_no_test_leakage_and_report_structure(monkeypatch):
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    seen = []
    orig = ShrinkageCalibrator.fit

    def spy(self, predictions, actuals, labels):
        seen.append(len(tuple(predictions)))
        return orig(self, predictions, actuals, labels)
    monkeypatch.setattr(ShrinkageCalibrator, "fit", spy)

    report = qualify_calibrated_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert seen == [s["validation"], s["validation"]]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "promot" in report["note"]
    assert set(report["calibration"]) == {"elo", "poisson"}
    assert set(report["models"]) == {"frequency", "elo", "poisson",
                                     "elo_calibrated", "poisson_calibrated"}
    assert sum(report["protocol"]["base_rates"].values()) == pytest.approx(1.0)
    for name, c in report["calibration"].items():
        assert 0.0 <= c["alpha"] <= 0.5
        assert report["models"][f"{name}_calibrated"]["parameters"]["alpha"] == c["alpha"]
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
            assert len(m[part]["reliability"]) == 10
    assert set(report["comparisons"]) == {"elo_calibrated", "poisson_calibrated"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and isinstance(c["calibration_pass"], bool)
        boot = c["brier_difference_bootstrap"]
        assert (boot["resamples"], boot["seed"]) == (50, 5) and c["reasons"]
    assert json.loads(json.dumps(report)) == report
