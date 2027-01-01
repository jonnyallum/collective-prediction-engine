import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    EloModel, Fixture, FrequencyBaseline, MetricError, PoissonModel, RESULTS, evaluate,
    paired_bootstrap_brier_diff, qualify_football, row_brier,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
BASE = {"A": 3, "B": 1, "C": 0, "D": 2}
L = RESULTS


def P(h, d, a):
    return {"home": h, "draw": d, "away": a}


def league(rounds=5):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(BASE, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               BASE[h] + 1, BASE[a]))
            day += 1
    return out


def bounds(fx):
    return fx[len(fx) // 2].kickoff, fx[3 * len(fx) // 4].kickoff


def test_row_brier():
    assert row_brier(P(0.5, 0.3, 0.2), "home", L) == pytest.approx(0.25 + 0.09 + 0.04)
    assert row_brier(P(1.0, 0.0, 0.0), "home", L) == 0.0
    assert row_brier(P(0.0, 0.0, 1.0), "home", L) == pytest.approx(2.0)
    with pytest.raises(MetricError):
        row_brier(P(0.5, 0.3, 0.2), "other", L)
    with pytest.raises(MetricError):
        row_brier(P(0.5, 0.5, 0.5), "home", L)


def test_bootstrap_deterministic_and_seed_sensitive():
    a = [P(0.4, 0.3, 0.3)] * 20
    b = [P(0.6, 0.2, 0.2) if i % 3 else P(0.2, 0.3, 0.5) for i in range(20)]
    y = ["home" if i % 2 else "away" for i in range(20)]
    r1 = paired_bootstrap_brier_diff(a, b, y, L, resamples=300, seed=7)
    r2 = paired_bootstrap_brier_diff(a, b, y, L, resamples=300, seed=7)
    r3 = paired_bootstrap_brier_diff(a, b, y, L, resamples=300, seed=8)
    assert r1 == r2 and r1 != r3
    assert (r1.resamples, r1.seed) == (300, 7)
    assert r1.ci_lower <= r1.mean_difference <= r1.ci_upper
    with pytest.raises(Exception):
        r1.seed = 1


def test_identical_predictions_zero_ci():
    preds = [P(0.5, 0.3, 0.2)] * 10
    r = paired_bootstrap_brier_diff(preds, preds, ["home"] * 5 + ["draw"] * 5, L, resamples=100, seed=1)
    assert (r.mean_difference, r.ci_lower, r.ci_upper) == (0.0, 0.0, 0.0)


def test_improvement_detected_with_positive_sign():
    base = [P(1 / 3, 1 / 3, 1 / 3)] * 40
    good = [P(0.8, 0.1, 0.1)] * 40
    r = paired_bootstrap_brier_diff(base, good, ["home"] * 40, L, resamples=200, seed=3)
    assert r.mean_difference > 0 and r.ci_lower > 0
    worse = paired_bootstrap_brier_diff(good, base, ["home"] * 40, L, resamples=200, seed=3)
    assert worse.ci_upper < 0


def test_calibration_criterion():
    from cpe import calibration_pass
    ok = evaluate([P(0.6, 0.2, 0.2)] * 100, ["home"] * 60 + ["away"] * 40, L)
    assert calibration_pass(ok)
    bad_bin = evaluate([P(0.6, 0.2, 0.2)] * 100, ["home"] * 40 + ["away"] * 60, L)
    assert not calibration_pass(bad_bin)
    # a badly calibrated bin with n < 30 is ignored when ECE stays within 0.03
    sparse = evaluate([P(0.9, 0.05, 0.05)] * 5 + [P(0.5, 0.3, 0.2)] * 995,
                      ["away"] * 5 + ["home"] * 500 + ["away"] * 495, L)
    assert sparse.ece <= 0.03 and calibration_pass(sparse)


def test_split_no_refit_and_report_structure(monkeypatch):
    fx = league()
    vs, ts = bounds(fx)
    fit_ids, updates = {}, []
    for cls in (FrequencyBaseline, EloModel, PoissonModel):
        orig = cls.fit

        def spy(self, fixtures, _orig=orig, _name=cls.__name__):
            fit_ids.setdefault(_name, []).append({f.fixture_id for f in fixtures})
            return _orig(self, fixtures)
        monkeypatch.setattr(cls, "fit", spy)
    orig_update = EloModel.update

    def spy_update(self, f):
        updates.append(f)
        return orig_update(self, f)
    monkeypatch.setattr(EloModel, "update", spy_update)

    report = qualify_football(fx, vs, ts, resamples=50, seed=5)
    train_ids = {f.fixture_id for f in fx if f.kickoff < vs}
    assert all(len(v) == 1 and v[0] == train_ids for v in fit_ids.values()) and len(fit_ids) == 3
    assert updates and all(f.kickoff < vs for f in updates)

    s = report["splits"]
    assert s["train"] + s["validation"] + s["test"] == len(fx)
    assert s["train"] == len(train_ids)
    assert set(report["models"]) == {"frequency", "elo", "poisson"}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert {"n", "brier", "log_loss", "accuracy", "ece", "reliability"} <= set(m[part])
            assert len(m[part]["reliability"]) == 10
        assert m["validation"]["n"] == s["validation"] and m["test"]["n"] == s["test"]
    assert set(report["comparisons"]) == {"elo", "poisson"}
    for c in report["comparisons"].values():
        assert {"lower_brier", "lower_log_loss", "calibration_pass", "accepted", "reasons"} <= set(c)
        assert (c["brier_difference_bootstrap"]["resamples"], c["brier_difference_bootstrap"]["seed"]) == (50, 5)
        assert isinstance(c["accepted"], bool) and c["reasons"]
    assert json.loads(json.dumps(report)) == report
