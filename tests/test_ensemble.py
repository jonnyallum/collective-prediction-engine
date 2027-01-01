import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpe import (  # noqa: E402
    DixonColesModel, EloModel, EnsembleCalibrator, Fixture, MetricError, RESULTS,
    qualify_ensemble_football,
)
import cpe.ensemble as ens  # noqa: E402
import cpe.qualify_ensemble as qe  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}
UNIFORM = {r: 1 / 3 for r in RESULTS}
ELO = {"home": 0.9, "draw": 0.05, "away": 0.05}
DC = {"home": 0.4, "draw": 0.3, "away": 0.3}


def league(rounds=6):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def splits(fx):
    return fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff


def test_grids_match_protocol():
    assert ens.WEIGHTS == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert ens.GAMMAS == (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    assert ens.ALPHAS == (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)


def test_selection_is_deterministic_and_validation_driven():
    args = ([ELO] * 5, [DC] * 5, ["home"] * 5, RESULTS, UNIFORM)
    a, b = EnsembleCalibrator().fit(*args), EnsembleCalibrator().fit(*args)
    assert (a.w, a.gamma, a.alpha) == (b.w, b.gamma, b.alpha) == (0.0, 1.5, 0.0)
    assert a.validation_log_loss == b.validation_log_loss > 0
    assert a.summary()["grids"]["w"] == list(ens.WEIGHTS)


def test_ties_resolve_to_earliest_grid_point():
    cal = EnsembleCalibrator().fit([UNIFORM] * 3, [UNIFORM] * 3, list(RESULTS), RESULTS, UNIFORM)
    assert (cal.w, cal.gamma, cal.alpha) == (0.0, 0.5, 0.0)


def test_predict_probabilities_valid_and_inputs_checked():
    cal = EnsembleCalibrator().fit([ELO, DC], [DC, ELO], ["home", "away"], RESULTS,
                                   {"home": 0.45, "draw": 0.25, "away": 0.30})
    p = cal.predict(ELO, {"home": 0.4 + 5e-10, "draw": 0.3, "away": 0.3})
    assert set(p) == set(RESULTS) and all(v >= 0 for v in p.values())
    assert sum(p.values()) == pytest.approx(1.0)
    with pytest.raises(MetricError):
        cal.predict(ELO, {"home": 0.5, "draw": 0.5})
    with pytest.raises(MetricError):
        cal.predict(ELO, {"home": 0.5, "draw": 0.5, "away": 0.5})
    with pytest.raises(MetricError):
        cal.fit([ELO], [DC], ["home"], RESULTS, UNIFORM)
    with pytest.raises(MetricError):
        EnsembleCalibrator().predict(ELO, DC)
    with pytest.raises(MetricError):
        EnsembleCalibrator().fit([ELO], [DC, DC], ["home"], RESULTS, UNIFORM)
    with pytest.raises(MetricError):
        EnsembleCalibrator(weights=(1.5,))
    with pytest.raises(AttributeError):
        cal.w = 1.0


@pytest.mark.parametrize("w, expected", [(0.0, ELO), (1.0, DC)])
def test_weight_extremes_equal_pure_models(w, expected):
    cal = EnsembleCalibrator(weights=(w,), gammas=(1.0,), alphas=(0.0,)).fit(
        [ELO, DC], [DC, ELO], ["home", "draw"], RESULTS, UNIFORM)
    assert cal.predict(ELO, DC) == pytest.approx(expected)


def test_no_test_leakage(monkeypatch):
    fx = league()
    vs, ts = splits(fx)
    fit_max, cal_calls = [], []
    for cls in (EloModel, DixonColesModel):
        orig = cls.fit

        def spy(self, fixtures, orig=orig):
            fit_max.append(max(f.kickoff for f in fixtures))
            return orig(self, fixtures)
        monkeypatch.setattr(cls, "fit", spy)
    orig_cal = EnsembleCalibrator.fit

    def cal_spy(self, elo_preds, dc_preds, actuals, labels, base_rates):
        cal_calls.append((len(tuple(elo_preds)), len(tuple(dc_preds)), len(tuple(actuals))))
        return orig_cal(self, elo_preds, dc_preds, actuals, labels, base_rates)
    monkeypatch.setattr(EnsembleCalibrator, "fit", cal_spy)
    report = qualify_ensemble_football(fx, vs, ts, resamples=20, seed=3)
    n = report["splits"]["validation"]
    assert fit_max and all(k < vs for k in fit_max)
    assert cal_calls == [(n, n, n)]
    monkeypatch.undo()
    flipped = [replace(f, home_goals=f.away_goals, away_goals=f.home_goals)
               if f.kickoff >= ts else f for f in fx]
    other = qualify_ensemble_football(flipped, vs, ts, resamples=20, seed=3)
    assert other["selected"] == report["selected"]
    assert other["models"]["ensemble"]["validation"] == report["models"]["ensemble"]["validation"]
    assert other["models"]["ensemble"]["test"] != report["models"]["ensemble"]["test"]


def test_synthetic_qualification_report():
    fx = league()
    vs, ts = splits(fx)
    report = qualify_ensemble_football(fx, vs, ts, resamples=50, seed=5)
    s, sel = report["splits"], report["selected"]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "Serie A" in report["note"]
    assert sel["w"] in ens.WEIGHTS and sel["gamma"] in ens.GAMMAS and sel["alpha"] in ens.ALPHAS
    assert set(report["models"]) == {"frequency", "elo", "dixon_coles", "ensemble"}
    assert report["models"]["frequency"]["parameters"] == {"smoothing": 1.0}
    assert report["models"]["ensemble"]["parameters"] == {
        k: sel[k] for k in ("w", "gamma", "alpha")}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    assert set(report["comparisons"]) == {"elo", "dixon_coles", "ensemble"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"] and "calibration_pass" in c
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    assert sel["validation_log_loss"] == pytest.approx(
        report["models"]["ensemble"]["validation"]["log_loss"])
    assert report == qualify_ensemble_football(fx, vs, ts, resamples=50, seed=5)
    assert json.loads(json.dumps(report)) == report


def test_report_markdown_renders():
    import run_cpe03h
    fx = league()
    report = qualify_ensemble_football(fx, *splits(fx), resamples=20, seed=1)
    report["protocol"] = run_cpe03h.PROTOCOL
    report["provenance"] = {"source_commit": "x", "csv_sha256": "y", "row_count": len(fx),
                            "exclusions": 0}
    text = run_cpe03h.markdown(report)
    assert "Selected parameters" in text and "not promoted" in text and qe.NOTE in text
