import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpe import (  # noqa: E402
    DixonColesModel, Fixture, FootballError, RESULTS, TemperatureCalibrator, log_loss,
    poisson_pmf, qualify_dixon_coles_football, result_of, tune_dixon_coles,
)
import cpe.qualify_dc as qdc  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def league(rounds=6):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def swing():
    """A dominates the first 20 days, B the last 20; unweighted the teams are symmetric."""
    out = []
    for d in range(40):
        a_wins = d < 20
        home, away = ("A", "B") if d % 2 == 0 else ("B", "A")
        winner = "A" if a_wins else "B"
        out.append(Fixture(f"s{d:03d}", T0 + timedelta(days=d), home, away,
                           3 if home == winner else 0, 3 if away == winner else 0))
    return out


def test_tau_corrects_only_low_scores_and_rejects_negative():
    base = DixonColesModel().fit(league())
    model = DixonColesModel(rho=0.1).fit(league())
    mu_h, mu_a = model.expected_goals("A", "C")
    m0, m = base.score_matrix("A", "C"), model.score_matrix("A", "C")
    factors = {(0, 0): 1 - mu_h * mu_a * 0.1, (0, 1): 1 + mu_h * 0.1,
               (1, 0): 1 + mu_a * 0.1, (1, 1): 0.9}
    assert m0[0][0] == pytest.approx(poisson_pmf(0, mu_h) * poisson_pmf(0, mu_a))
    for i in range(11):
        for j in range(11):
            assert m[i][j] == pytest.approx(m0[i][j] * factors.get((i, j), 1.0))
    with pytest.raises(FootballError):
        DixonColesModel(rho=10.0).fit(league()).score_matrix("A", "C")


def test_fit_directional_sanity_and_probabilities():
    model = DixonColesModel().fit(league())
    assert model.attack["A"] > model.attack["D"] > model.attack["B"] > model.attack["C"]
    assert model.home_advantage > 1.0
    p = model.predict(Fixture("x", T0, "A", "C", 0, 0))
    assert sum(p.values()) == pytest.approx(1.0) and p["home"] > p["away"]
    unseen = model.predict(Fixture("y", T0, "Z", "Q", 0, 0))
    assert sum(unseen.values()) == pytest.approx(1.0) and unseen["home"] > unseen["away"]
    assert model.predict(Fixture("x", T0, "A", "C", 0, 0)) == p
    with pytest.raises(FootballError):
        DixonColesModel().expected_goals("A", "B")
    with pytest.raises(FootballError):
        DixonColesModel().fit([])


@pytest.mark.parametrize("kwargs", [{"smoothing": -1}, {"max_iter": 0}, {"tol": 0},
                                    {"max_goals": 0}, {"rho": float("nan")},
                                    {"half_life_days": 0}, {"half_life_days": True}])
def test_parameter_validation(kwargs):
    with pytest.raises(FootballError):
        DixonColesModel(**kwargs)


def test_time_decay_favours_recent_form():
    plain = DixonColesModel().fit(swing())
    decayed = DixonColesModel(half_life_days=10).fit(swing())
    assert plain.attack["A"] == pytest.approx(plain.attack["B"], abs=1e-6)
    assert decayed.attack["B"] > decayed.attack["A"] * 1.1
    assert decayed.expected_goals("B", "A")[0] > plain.expected_goals("B", "A")[0]


def test_tuning_selects_on_validation_only_in_grid_order(monkeypatch):
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    fit_max, calls = [], []
    orig = DixonColesModel.fit

    def spy(self, fixtures):
        fit_max.append(max(f.kickoff for f in fixtures))
        return orig(self, fixtures)
    monkeypatch.setattr(DixonColesModel, "fit", spy)
    orig_cal = TemperatureCalibrator.fit

    def cal_spy(self, predictions, actuals, labels):
        calls.append((len(tuple(predictions)), len(tuple(actuals))))
        return orig_cal(self, predictions, actuals, labels)
    monkeypatch.setattr(TemperatureCalibrator, "fit", cal_spy)

    report = qualify_dixon_coles_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert len(fit_max) == 24 and all(k < vs for k in fit_max)
    assert calls == [(s["validation"], s["validation"])]
    sel = report["selected"]["parameters"]
    assert sel["rho"] in qdc.RHOS and sel["half_life_days"] in qdc.HALF_LIVES
    assert sel["smoothing"] in qdc.SMOOTHINGS
    monkeypatch.undo()
    train = [f for f in fx if f.kickoff < vs]
    val = [f for f in fx if vs <= f.kickoff < ts]
    actuals = [result_of(f) for f in val]
    best = tune_dixon_coles(train, val, actuals)
    assert best["params"] == sel
    assert best["score"] == pytest.approx(
        log_loss([best["model"].predict(f) for f in val], actuals, RESULTS))
    assert best["score"] == pytest.approx(report["selected"]["validation_log_loss"])


def test_qualification_structure_and_determinism():
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    report = qualify_dixon_coles_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "fresh" in report["note"]
    assert 0.5 <= report["selected"]["gamma"] <= 1.5
    assert set(report["models"]) == {"frequency", "dixon_coles", "dixon_coles_calibrated"}
    assert report["models"]["frequency"]["parameters"] == {"smoothing": 1.0}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    assert (report["models"]["dixon_coles_calibrated"]["validation"]["log_loss"]
            <= report["models"]["dixon_coles"]["validation"]["log_loss"] + 1e-12)
    assert set(report["comparisons"]) == {"dixon_coles", "dixon_coles_calibrated"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"] and "calibration_pass" in c
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    assert report == qualify_dixon_coles_football(fx, vs, ts, resamples=50, seed=5)
    assert json.loads(json.dumps(report)) == report


def test_report_markdown_renders():
    import run_cpe03e
    fx = league()
    report = qualify_dixon_coles_football(fx, fx[len(fx) // 2].kickoff,
                                          fx[3 * len(fx) // 4].kickoff, resamples=20, seed=1)
    report["protocol"] = run_cpe03e.PROTOCOL
    report["provenance"] = {"source_commit": "x", "csv_sha256": "y", "row_count": len(fx),
                            "exclusions": 0}
    text = run_cpe03e.markdown(report)
    assert "Selected parameters and gamma" in text and "not promoted" in text
    assert qdc.NOTE in text
