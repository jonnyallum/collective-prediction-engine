import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpe import (  # noqa: E402
    GAMMAS, Fixture, MetricError, RESULTS, TemperatureCalibrator, log_loss,
    qualify_tuned_football, result_of, tune_elo, tune_poisson,
)
import cpe.tune as tune  # noqa: E402

L = RESULTS
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def P(h, d, a):
    return {"home": h, "draw": d, "away": a}


def league(rounds=6):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def test_gamma_grid_and_temperature_improves_overconfident_probs():
    assert len(GAMMAS) == 21 and GAMMAS[0] == 0.5 and GAMMAS[-1] == 1.5
    preds = [P(0.9, 0.05, 0.05)] * 100
    actuals = ["home"] * 45 + ["draw"] * 25 + ["away"] * 30
    cal = TemperatureCalibrator().fit(preds, actuals, L)
    assert cal.gamma < 1.0 and cal.validation_log_loss < log_loss(preds, actuals, L)
    out = cal.calibrate(P(0.6, 0.3, 0.1))
    assert sum(out.values()) == pytest.approx(1.0) and all(v >= 0 for v in out.values())


def test_determinism_tie_and_validity():
    preds, actuals = [P(0.5, 0.3, 0.2)] * 6, ["home", "draw", "away"] * 2
    a = TemperatureCalibrator().fit(preds, actuals, L)
    b = TemperatureCalibrator().fit(preds, actuals, L)
    assert (a.gamma, a.validation_log_loss) == (b.gamma, b.validation_log_loss)
    uniform = TemperatureCalibrator().fit([P(1 / 3, 1 / 3, 1 / 3)] * 3, list(L), L)
    assert uniform.gamma == 0.5  # every gamma ties -> smallest
    with pytest.raises(MetricError):
        TemperatureCalibrator().calibrate(P(0.5, 0.3, 0.2))
    with pytest.raises(MetricError):
        a.fit(preds, actuals, L)
    with pytest.raises(MetricError):
        a.calibrate(P(0.5, 0.5, 0.5))
    with pytest.raises(MetricError):
        TemperatureCalibrator(gammas=(0.0,))


def test_tuning_grid_selection_uses_train_and_validation_only():
    fx = league()
    train, val = fx[:len(fx) // 2], fx[len(fx) // 2:3 * len(fx) // 4]
    actuals = [result_of(f) for f in val]
    elo = tune_elo(train, val, actuals)
    assert elo["params"]["home_advantage"] in (50.0, 65.0, 80.0)
    assert elo["params"]["initial_rating"] == 1500.0
    assert elo["score"] == pytest.approx(
        log_loss([elo["model"].predict(f) for f in val], actuals, L))
    assert len(elo["model"]._seen) == len(train)
    poi = tune_poisson(train, val, actuals)
    assert poi["params"]["smoothing"] in (0.5, 1.0, 2.0, 5.0, 10.0)
    assert (poi["params"]["max_iter"], poi["params"]["tol"]) == (200, 1e-9)
    assert poi["score"] == pytest.approx(
        log_loss([poi["model"].predict(f) for f in val], actuals, L))
    again = tune_elo(train, val, actuals)
    assert (again["params"], again["score"]) == (elo["params"], elo["score"])


def test_tuned_qualification_structure_and_no_test_leakage(monkeypatch):
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    fitted = []
    orig = TemperatureCalibrator.fit

    def spy(self, predictions, actuals, labels):
        fitted.append((len(tuple(predictions)), len(tuple(actuals))))
        return orig(self, predictions, actuals, labels)
    monkeypatch.setattr(TemperatureCalibrator, "fit", spy)

    report = qualify_tuned_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert fitted == [(s["validation"], s["validation"])] * 2
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "fresh" in report["note"]
    assert set(report["selected"]) == {"elo", "poisson"}
    for name, sel in report["selected"].items():
        assert 0.5 <= sel["gamma"] <= 1.5 and sel["parameters"]
        assert report["calibrators"][name]["gamma"] == sel["gamma"]
    assert report["models"]["frequency"]["parameters"] == {"smoothing": 1.0}
    assert set(report["models"]) == {"frequency", "elo", "poisson", "elo_calibrated",
                                     "poisson_calibrated"}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    for name in ("elo", "poisson"):
        assert (report["models"][name + "_calibrated"]["validation"]["log_loss"]
                <= report["models"][name]["validation"]["log_loss"] + 1e-12)
    assert set(report["comparisons"]) == {"elo", "poisson", "elo_calibrated", "poisson_calibrated"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"] and "calibration_pass" in c
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    assert report == qualify_tuned_football(fx, vs, ts, resamples=50, seed=5)
    assert json.loads(json.dumps(report)) == report


def test_report_markdown_renders():
    import run_cpe03c
    fx = league()
    report = qualify_tuned_football(fx, fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff,
                                    resamples=20, seed=1)
    report["protocol"] = run_cpe03c.PROTOCOL
    report["provenance"] = {"source_commit": "x", "csv_sha256": "y", "row_count": len(fx),
                            "exclusions": 0}
    text = run_cpe03c.markdown(report)
    assert "Selected parameters and gamma" in text and "not promoted" in text
    assert tune.NOTE in text
