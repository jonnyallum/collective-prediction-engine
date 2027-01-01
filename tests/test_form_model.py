import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path
from types import MappingProxyType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    GAMMAS, RESULTS, FootballError, Fixture, FormLogisticModel, qualify_form_football,
    result_of,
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


def fx(h, a, hg=0, ag=0, fid="x"):
    return Fixture(fid, T0 + timedelta(days=500), h, a, hg, ag)


TRAIN = league(6)


def test_parameter_validation():
    for kw in ({"l2": -1}, {"l2": float("nan")}, {"l2": True}, {"max_iter": 0},
               {"max_iter": 1.5}, {"lr": 0}, {"lr": float("inf")}):
        with pytest.raises(FootballError):
            FormLogisticModel(**kw)
    with pytest.raises(FootballError):
        FormLogisticModel().predict(fx("A", "B"))
    with pytest.raises(FootballError):
        FormLogisticModel().fit([])


def test_deterministic_fit_and_first_step_bias():
    a, b = FormLogisticModel().fit(TRAIN), FormLogisticModel().fit(TRAIN)
    assert a.weights == b.weights and a.means == b.means and a.stds == b.stds
    one = FormLogisticModel(max_iter=1, lr=0.5).fit(TRAIN)
    freq = [sum(result_of(f) == r for f in TRAIN) / len(TRAIN) for r in RESULTS]
    for k in range(3):
        assert one.weights[k][-1] == pytest.approx(0.5 * (freq[k] - 1 / 3))


def test_l2_shrinks_weights():
    def norm(m):
        return sum(w * w for row in m.weights for w in row[:-1])
    assert norm(FormLogisticModel(l2=10.0).fit(TRAIN)) < norm(FormLogisticModel(l2=0.01).fit(TRAIN))


def test_probabilities_valid_including_unseen_teams():
    m = FormLogisticModel().fit(TRAIN)
    for f in (fx("A", "B"), fx("Z", "Y"), fx("A", "Z")):
        p = m.predict(f)
        assert isinstance(p, MappingProxyType) and tuple(p) == RESULTS
        assert sum(p.values()) == pytest.approx(1.0) and all(0 <= v <= 1 for v in p.values())


def test_no_future_leakage():
    m = FormLogisticModel().fit(TRAIN)
    probe = fx("A", "C", 0, 0, "probe")
    before = m.predict(probe)
    ratings, history = dict(m.ratings), {k: tuple(v) for k, v in m.history.items()}
    for f in league(12)[len(TRAIN):]:  # predicting later fixtures must not update the state
        m.predict(f)
        assert m.predict(replace(f, home_goals=9, away_goals=0)) == m.predict(f)
    assert m.predict(probe) == before and m.ratings == ratings
    assert {k: tuple(v) for k, v in m.history.items()} == history
    assert FormLogisticModel().fit(TRAIN).predict(probe) == before


def test_directional_sanity():
    m = FormLogisticModel(l2=0.01).fit(TRAIN)
    assert m.predict(fx("A", "C"))["home"] > m.predict(fx("A", "C"))["away"]
    assert m.predict(fx("A", "B"))["home"] > m.predict(fx("C", "B"))["home"]
    assert m.predict(fx("B", "A"))["away"] > m.predict(fx("B", "C"))["away"]
    assert m.predict(fx("A", "C"))["home"] > m.predict(fx("C", "A"))["home"]


def test_qualify_report_and_test_outcomes_do_not_affect_selection():
    fixtures = league(12)
    v, t = T0 + timedelta(days=72), T0 + timedelta(days=108)
    rep = qualify_form_football(fixtures, v, t, resamples=50)
    json.dumps(rep)
    assert rep["exploratory_reused_test"] is True and "nothing here is promoted" in rep["note"]
    assert rep["selected"]["l2"] in (0.01, 0.1, 1.0) and rep["selected"]["gamma"] in GAMMAS
    assert set(rep["models"]) == {"frequency", "form_logistic", "form_logistic_calibrated"}
    for name in ("form_logistic", "form_logistic_calibrated"):
        for part in ("validation", "test"):
            assert rep["models"][name][part]["reliability"]
        c = rep["comparisons"][name]
        assert c["promoted"] is False and c["brier_difference_bootstrap"]["resamples"] == 50
        assert c["brier_difference_bootstrap"]["seed"] == 20270101
    flipped = [replace(f, home_goals=0, away_goals=5) if f.kickoff >= t else f for f in fixtures]
    rep2 = qualify_form_football(flipped, v, t, resamples=50)
    assert rep2["selected"] == rep["selected"]
    assert rep2["models"]["form_logistic"]["validation"] == rep["models"]["form_logistic"]["validation"]
    assert rep2["models"]["form_logistic"]["test"] != rep["models"]["form_logistic"]["test"]
    with pytest.raises(FootballError):
        qualify_form_football(fixtures, v, T0 + timedelta(days=9999))
