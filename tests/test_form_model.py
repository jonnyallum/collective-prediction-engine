import math
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    Fixture, FootballError, FormLogisticModel, RESULTS, qualify_form_football,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def league(rounds=12):
    out, day = [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a,
                               STRENGTH[h] + 1, STRENGTH[a]))
            day += 1
    return out


def fx(home, away, hg=0, ag=0, fid="x"):
    return Fixture(fid, T0 + timedelta(days=500), home, away, hg, ag)


def norm(model):
    return math.sqrt(sum(w * w for row in model.weights for w in row))


def test_parameter_validation():
    for kwargs in ({"l2": -1}, {"l2": float("nan")}, {"l2": True}, {"lr": 0},
                   {"lr": float("inf")}, {"max_iter": 0}, {"max_iter": 2.5}):
        with pytest.raises(FootballError):
            FormLogisticModel(**kwargs)
    with pytest.raises(FootballError):
        FormLogisticModel().predict(fx("A", "B"))
    with pytest.raises(FootballError):
        FormLogisticModel().fit([])
    model = FormLogisticModel().fit(league(2))
    with pytest.raises(FootballError):
        model.fit(league(2))


def test_probabilities_sum_to_one_and_unseen_teams_neutral():
    model = FormLogisticModel().fit(league(4))
    for f in (fx("A", "C"), fx("Z", "Y")):
        p = model.predict(f)
        assert set(p) == set(RESULTS)
        assert sum(p.values()) == pytest.approx(1.0)
        assert all(0 < v < 1 for v in p.values())
    with pytest.raises(TypeError):
        model.predict(fx("A", "C"))["home"] = 1.0


def test_deterministic_weights():
    a = FormLogisticModel().fit(league(4))
    b = FormLogisticModel().fit(list(reversed(league(4))))
    assert a.weights == b.weights and a.bias == b.bias


def test_directional_sanity():
    model = FormLogisticModel(l2=0.01).fit(league(8))
    strong_home, weak_home = model.predict(fx("A", "C")), model.predict(fx("C", "A"))
    assert strong_home["home"] > weak_home["home"]
    assert strong_home["away"] < weak_home["away"]


def test_high_l2_shrinks_weights():
    data = league(8)
    assert norm(FormLogisticModel(l2=10.0).fit(data)) < norm(FormLogisticModel(l2=0.01).fit(data))


def test_no_future_leakage():
    data = league(6)
    train = data[:48]
    model = FormLogisticModel().fit(train)
    before = [dict(model.predict(f)) for f in data[48:]]
    altered = [replace(f, home_goals=9, away_goals=0) for f in data[48:]]
    assert [dict(model.predict(f)) for f in altered] == before
    assert FormLogisticModel().fit(train).weights == model.weights
    assert [dict(model.predict(f)) for f in data[48:]] == before  # predict never updates state


def test_tune_and_report_synthetic():
    data = league(12)
    report = qualify_form_football(data, T0 + timedelta(days=80), T0 + timedelta(days=112),
                                   resamples=50)
    assert report["exploratory_reused_test"] is True
    assert "not promoted" in report["note"] or "nothing here is promoted" in report["note"]
    assert report["selected"]["l2"] in (0.01, 0.1, 1.0)
    assert 0.5 <= report["selected"]["gamma"] <= 1.5
    assert set(report["models"]) == {"frequency", "form_logistic", "form_logistic_calibrated"}
    for m in report["models"].values():
        for part in ("validation", "test"):
            assert m[part]["n"] > 0 and m[part]["reliability"]
    for c in report["comparisons"].values():
        assert c["promoted"] is False
        assert c["brier_difference_bootstrap"]["resamples"] == 50
        assert c["brier_difference_bootstrap"]["seed"] == 20270101
    with pytest.raises(FootballError):
        qualify_form_football(data[:40], T0 + timedelta(days=80), T0 + timedelta(days=112))
