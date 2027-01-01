import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpe import (  # noqa: E402
    CollectiveAggregator, DixonColesModel, EloModel, Fixture, FormLogisticModel, MetricError,
    RESULTS, qualify_collective_football,
)
import cpe.collective as col  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}
UNIFORM = {r: 1 / 3 for r in RESULTS}
P1 = {"home": 0.8, "draw": 0.1, "away": 0.1}
P2 = {"home": 0.2, "draw": 0.3, "away": 0.5}
P3 = {"home": 0.3, "draw": 0.4, "away": 0.3}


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
    assert len(col.WEIGHTS) == 16 and col.WEIGHTS[0] == (0.0, 0.0, 1.0)
    assert col.WEIGHTS[-2] == (1.0, 0.0, 0.0) and col.WEIGHTS[-1] == (1 / 3, 1 / 3, 1 / 3)
    assert all(math.isclose(sum(w), 1.0) for w in col.WEIGHTS)
    assert col.GAMMAS == (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    assert col.ALPHAS == (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
    assert col.FAMILIES == ("linear", "log_pool")


def test_selection_is_deterministic_and_exposed():
    args = ([[P1] * 4, [P2] * 4, [P3] * 4], ["home"] * 4, RESULTS, UNIFORM)
    a, b = CollectiveAggregator().fit(*args), CollectiveAggregator().fit(*args)
    assert (a.family, a.w, a.gamma, a.alpha) == (b.family, b.w, b.gamma, b.alpha)
    assert a.validation_log_loss == b.validation_log_loss > 0
    s = a.summary()
    assert s["family"] == a.family and s["w"] == list(a.w) and len(s["grids"]["w"]) == 16
    with pytest.raises(AttributeError):
        a.gamma = 1.0
    with pytest.raises(MetricError):
        a.fit(*args)


def test_ties_resolve_to_earliest_candidate():
    cal = CollectiveAggregator().fit([[UNIFORM] * 3] * 3, list(RESULTS), RESULTS, UNIFORM)
    assert (cal.family, cal.w, cal.gamma, cal.alpha) == ("linear", (0.0, 0.0, 1.0), 0.5, 0.0)


def test_predict_probabilities_valid_and_inputs_checked():
    cal = CollectiveAggregator().fit([[P1, P2], [P2, P3], [P3, P1]], ["home", "away"],
                                     RESULTS, {"home": 0.45, "draw": 0.25, "away": 0.30})
    p = cal.predict([P1, {"home": 0.2 + 5e-10, "draw": 0.3, "away": 0.5}, P3])
    assert set(p) == set(RESULTS) and all(v >= 0 for v in p.values())
    assert sum(p.values()) == pytest.approx(1.0)
    with pytest.raises(MetricError):
        cal.predict([P1, P2, {"home": 0.5, "draw": 0.5}])
    with pytest.raises(MetricError):
        cal.predict([P1, P2])
    with pytest.raises(MetricError):
        CollectiveAggregator().predict([P1, P2, P3])
    with pytest.raises(MetricError):
        CollectiveAggregator().fit([[P1], [P2]], ["home"], RESULTS, UNIFORM)
    with pytest.raises(MetricError):
        CollectiveAggregator().fit([[P1], [P2], [P3, P3]], ["home"], RESULTS, UNIFORM)
    with pytest.raises(MetricError):
        CollectiveAggregator(weights=((0.5, 0.5, 0.5),))


def _fixed(family, w):
    return CollectiveAggregator(families=(family,), weights=(w,), gammas=(1.0,), alphas=(0.0,)) \
        .fit([[P1], [P2], [P3]], ["home"], RESULTS, UNIFORM)


def test_linear_and_log_pool_behavior():
    w = (0.5, 0.25, 0.25)
    lin, log = _fixed("linear", w).predict([P1, P2, P3]), _fixed("log_pool", w).predict([P1, P2, P3])
    assert lin["home"] == pytest.approx(0.5 * 0.8 + 0.25 * 0.2 + 0.25 * 0.3)
    raw = {k: math.exp(0.5 * math.log(P1[k]) + 0.25 * math.log(P2[k]) + 0.25 * math.log(P3[k]))
           for k in RESULTS}
    assert log == pytest.approx({k: v / sum(raw.values()) for k, v in raw.items()})
    assert lin != pytest.approx(log)


@pytest.mark.parametrize("family", col.FAMILIES)
@pytest.mark.parametrize("i", range(3))
def test_weight_extremes_equal_single_specialist(family, i):
    w = tuple(1.0 if j == i else 0.0 for j in range(3))
    specs = [P1, P2, P3]
    assert _fixed(family, w).predict(specs) == pytest.approx(specs[i])


def test_log_pool_clips_zero_probabilities():
    zero = {"home": 0.0, "draw": 0.5, "away": 0.5}
    p = _fixed("log_pool", (1 / 3, 1 / 3, 1 / 3)).predict([zero, P2, P3])
    assert all(math.isfinite(v) and v >= 0 for v in p.values())
    assert sum(p.values()) == pytest.approx(1.0)


def test_no_test_leakage(monkeypatch):
    fx = league()
    vs, ts = splits(fx)
    fit_max, cal_calls = [], []
    for cls in (EloModel, DixonColesModel, FormLogisticModel):
        orig = cls.fit

        def spy(self, fixtures, orig=orig):
            fit_max.append(max(f.kickoff for f in fixtures))
            return orig(self, fixtures)
        monkeypatch.setattr(cls, "fit", spy)
    orig_cal = CollectiveAggregator.fit

    def cal_spy(self, specialist_preds, actuals, labels, base_rates):
        specialist_preds = [tuple(s) for s in specialist_preds]
        cal_calls.append(([len(s) for s in specialist_preds], len(tuple(actuals))))
        return orig_cal(self, specialist_preds, actuals, labels, base_rates)
    monkeypatch.setattr(CollectiveAggregator, "fit", cal_spy)
    report = qualify_collective_football(fx, vs, ts, resamples=20, seed=3)
    n = report["splits"]["validation"]
    assert fit_max and all(k < vs for k in fit_max)
    assert cal_calls == [([n, n, n], n)]
    monkeypatch.undo()
    flipped = [replace(f, home_goals=f.away_goals, away_goals=f.home_goals)
               if f.kickoff >= ts else f for f in fx]
    other = qualify_collective_football(flipped, vs, ts, resamples=20, seed=3)
    assert other["selected"] == report["selected"]
    assert other["models"]["collective"]["validation"] == report["models"]["collective"]["validation"]
    assert other["models"]["collective"]["test"] != report["models"]["collective"]["test"]


def test_synthetic_qualification_report():
    import run_cpe04
    import cpe.qualify_collective as qc
    fx = league()
    vs, ts = splits(fx)
    report = qualify_collective_football(fx, vs, ts, resamples=50, seed=5)
    s, sel = report["splits"], report["selected"]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert report["exploratory_reused_test"] is True and "nothing here is promoted" in report["note"]
    assert sel["family"] in col.FAMILIES and tuple(sel["w"]) in col.WEIGHTS
    assert sel["gamma"] in col.GAMMAS and sel["alpha"] in col.ALPHAS
    assert set(report["models"]) == {"frequency", "elo", "dixon_coles", "form_logistic",
                                     "collective"}
    assert report["models"]["frequency"]["parameters"] == {"smoothing": 1.0}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
    assert set(report["comparisons"]) == {"elo", "dixon_coles", "form_logistic", "collective"}
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["reasons"] and "calibration_pass" in c
        assert (c["brier_difference_bootstrap"]["resamples"],
                c["brier_difference_bootstrap"]["seed"]) == (50, 5)
    assert sel["validation_log_loss"] == pytest.approx(
        report["models"]["collective"]["validation"]["log_loss"])
    assert report == qualify_collective_football(fx, vs, ts, resamples=50, seed=5)
    assert json.loads(json.dumps(report)) == report
    report["protocol"] = run_cpe04.PROTOCOL
    report["provenance"] = {"source_commit": "x", "csv_sha256": "y", "row_count": len(fx),
                            "exclusions": 0}
    text = run_cpe04.markdown(report)
    assert "Selected parameters" in text and "not promoted" in text and qc.NOTE in text
