import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpe import (  # noqa: E402
    EnsembleCalibrator, Fixture, MetricError, RESULTS, qualify_ensemble_football,
)
import cpe.qualify_ensemble as qe  # noqa: E402

L = RESULTS
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}
RATES = {"home": 0.45, "draw": 0.25, "away": 0.30}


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


def sample():
    elo = [P(0.6, 0.25, 0.15), P(0.3, 0.3, 0.4), P(0.5, 0.3, 0.2)] * 4
    dc = [P(0.5, 0.3, 0.2), P(0.2, 0.3, 0.5), P(0.4, 0.3, 0.3)] * 4
    return elo, dc, ["home", "away", "draw"] * 4


def test_deterministic_selection_and_grid():
    elo, dc, y = sample()
    a = EnsembleCalibrator().fit(elo, dc, y, L, RATES)
    b = EnsembleCalibrator().fit(elo, dc, y, L, RATES)
    assert (a.weight, a.gamma, a.alpha, a.validation_log_loss) == (
        b.weight, b.gamma, b.alpha, b.validation_log_loss)
    assert a.weight in (0.0, 0.25, 0.5, 0.75, 1.0)
    assert 0.5 <= a.gamma <= 1.5 and 0.0 <= a.alpha <= 0.4
    s = a.summary()
    assert len(s["grid"]["gammas"]) == 11 and len(s["grid"]["alphas"]) == 9
    with pytest.raises(MetricError):
        a.fit(elo, dc, y, L, RATES)
    with pytest.raises(MetricError):
        EnsembleCalibrator().predict(elo[0], dc[0])


def test_tie_break_takes_first_grid_point():
    u = [P(1 / 3, 1 / 3, 1 / 3)] * 3
    cal = EnsembleCalibrator().fit(u, u, list(L), L, dict.fromkeys(L, 1 / 3))
    assert (cal.weight, cal.gamma, cal.alpha) == (0.0, 0.5, 0.0)


def test_probability_validity_and_validation():
    elo, dc, y = sample()
    cal = EnsembleCalibrator().fit(elo, dc, y, L, RATES)
    out = cal.predict(P(0.6, 0.25, 0.15), P(0.5, 0.3, 0.2))
    assert sum(out.values()) == pytest.approx(1.0) and all(v > 0 for v in out.values())
    with pytest.raises(MetricError):
        cal.predict(P(0.5, 0.5, 0.5), P(0.5, 0.3, 0.2))
    with pytest.raises(MetricError):
        EnsembleCalibrator().fit(elo, dc[:-1], y, L, RATES)


def test_weight_extremes_equal_pure_models():
    elo, dc, y = sample()
    for w, pure in ((0.0, elo), (1.0, dc)):
        cal = EnsembleCalibrator(weights=(w,), gammas=(1.0,), alphas=(0.0,)).fit(
            elo, dc, y, L, RATES)
        for e, d, p in zip(elo, dc, pure):
            out = cal.predict(e, d)
            assert all(out[k] == pytest.approx(p[k]) for k in L)


def test_qualification_structure_no_test_leakage(monkeypatch):
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    fitted = []
    orig = EnsembleCalibrator.fit

    def spy(self, elo_preds, dc_preds, actuals, labels, base_rates):
        fitted.append((len(list(elo_preds)), len(list(dc_preds)), len(list(actuals))))
        return orig(self, elo_preds, dc_preds, actuals, labels, base_rates)
    monkeypatch.setattr(EnsembleCalibrator, "fit", spy)

    report = qualify_ensemble_football(fx, vs, ts, resamples=50, seed=5)
    s = report["splits"]
    assert fitted == [(s["validation"],) * 3]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "Serie A" in report["note"]
    sel = report["selected"]
    assert report["models"]["ensemble"]["parameters"] == {
        k: sel[k] for k in ("weight", "gamma", "alpha")}
    assert set(report["models"]) == {"frequency", "elo", "dixon_coles", "ensemble"}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    assert set(report["comparisons"]) == {"elo", "dixon_coles", "ensemble"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"] and "calibration_pass" in c
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    assert report == qualify_ensemble_football(fx, vs, ts, resamples=50, seed=5)
    assert json.loads(json.dumps(report)) == report


def test_test_labels_do_not_change_selection():
    fx = league()
    vs, ts = fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff
    base = qualify_ensemble_football(fx, vs, ts, resamples=10, seed=1)
    flipped = [Fixture(f.fixture_id, f.kickoff, f.home, f.away, f.away_goals, f.home_goals)
               if f.kickoff >= ts else f for f in fx]
    other = qualify_ensemble_football(flipped, vs, ts, resamples=10, seed=1)
    assert base["selected"] == other["selected"]
    assert base["models"]["ensemble"]["validation"] == other["models"]["ensemble"]["validation"]
    assert qe.NOTE in base["note"]


def test_report_markdown_renders():
    import run_cpe03h
    fx = league()
    report = qualify_ensemble_football(fx, fx[len(fx) // 2].kickoff,
                                       fx[3 * len(fx) // 4].kickoff, resamples=20, seed=1)
    report["protocol"] = run_cpe03h.PROTOCOL
    report["provenance"] = {"source_commit": "x", "csv_sha256": "y", "row_count": len(fx),
                            "exclusions": 0}
    text = run_cpe03h.markdown(report)
    assert "Selected ensemble" in text and "not promoted" in text
