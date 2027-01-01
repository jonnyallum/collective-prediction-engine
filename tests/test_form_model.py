import math
import random
import sys
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path
from types import MappingProxyType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    GAMMAS, FormLogisticModel, Fixture, FootballError, RESULTS, qualify_form_football,
    result_of, tune_form,
)
from cpe.form_model import _features, _replay  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STRENGTH = {"A": 3, "B": 1, "C": 0, "D": 2}


def league(rounds=6, noisy=False, seed=7):
    rng, out, day = random.Random(seed), [], 0
    for _ in range(rounds):
        for h, a in permutations(STRENGTH, 2):
            hg = rng.randint(0, 1 + STRENGTH[h]) if noisy else STRENGTH[h] + 1
            ag = rng.randint(0, 1 + STRENGTH[a]) if noisy else STRENGTH[a]
            out.append(Fixture(f"f{day:03d}", T0 + timedelta(days=day), h, a, hg, ag))
            day += 1
    return out


def fx(fid, day, h, a, hg, ag):
    return Fixture(fid, T0 + timedelta(days=day), h, a, hg, ag)


def weight_norm(model):
    return math.sqrt(sum(w * w for wk in model.weights for w in wk[:-1]))


def test_parameter_validation():
    for bad in ({"l2": -1}, {"l2": float("nan")}, {"l2": True}, {"max_iter": 0},
                {"max_iter": 1.5}, {"lr": 0}, {"lr": float("inf")}):
        with pytest.raises(FootballError):
            FormLogisticModel(**bad)
    with pytest.raises(FootballError):
        FormLogisticModel().predict(league()[0])
    with pytest.raises(FootballError):
        FormLogisticModel().fit([])


def test_unseen_teams_are_neutral():
    feats = _features({}, {}, "X", "Y")
    assert feats == (pytest.approx(1 / (1 + 10 ** (-65 / 400))), 1.0, 0.0, 1.0, 0.0)


def test_last_five_window_and_points():
    rows = [fx(f"w{i}", i, "A", "B", 2, 0) for i in range(7)]
    _, _, history = _replay(rows)
    assert history["A"] == ((3, 2),) * 5 and history["B"] == ((0, -2),) * 5


def test_simultaneous_kickoffs_use_pre_kickoff_state_even_with_overlap():
    early = [fx("e1", 0, "A", "B", 3, 0), fx("e2", 1, "C", "A", 0, 1)]
    group = [fx("g1", 5, "A", "B", 2, 0), fx("g2", 5, "A", "C", 0, 4), fx("g3", 5, "D", "A", 1, 1)]
    ratings, history = _replay(early)[1:]
    rows, after, hist_after = _replay(early + group)
    by_id = {f.fixture_id: feats for f, feats, _ in rows}
    for f in group:
        assert by_id[f.fixture_id] == _features(ratings, history, f.home_team, f.away_team)
    shuffled = [fx("g3", 5, "D", "A", 1, 1), fx("g2", 5, "A", "C", 0, 4), fx("g1", 5, "A", "B", 2, 0)]
    assert {f.fixture_id: x for f, x, _ in _replay(early + shuffled)[0]} == by_id
    delta = (20 * ((1.0 - by_id["g1"][0]) + (0.0 - by_id["g2"][0]))
             - 20 * (0.5 - by_id["g3"][0]))
    assert after["A"] == pytest.approx(ratings["A"] + delta)
    assert hist_after["A"][-3:] == ((3, 2), (0, -4), (1, 0))


def test_simultaneous_result_does_not_change_sibling_features():
    base = [fx("e", 0, "A", "B", 1, 0), fx("s1", 5, "A", "C", 1, 0), fx("s2", 5, "B", "C", 0, 0)]
    changed = [base[0], fx("s1", 5, "A", "C", 0, 5), base[2]]
    feats = lambda fs: {f.fixture_id: x for f, x, _ in _replay(fs)[0]}  # noqa: E731
    assert feats(base) == feats(changed)


def test_no_future_leakage_into_fit_selection_or_validation():
    data = league(12, noisy=True)
    vs, ts = T0 + timedelta(days=84), T0 + timedelta(days=120)
    altered = [f if f.kickoff < ts else fx(f.fixture_id, (f.kickoff - T0).days, f.home_team,
                                           f.away_team, f.away_goals, f.home_goals) for f in data]
    a = qualify_form_football(data, vs, ts, resamples=50)
    b = qualify_form_football(altered, vs, ts, resamples=50)
    assert a["selected"] == b["selected"]
    assert a["models"]["form_logistic"]["validation"] == b["models"]["form_logistic"]["validation"]
    train = [f for f in data if f.kickoff < vs]
    model = FormLogisticModel(max_iter=20).fit(train)
    state = (dict(model.ratings), dict(model.history), model.weights)
    model.predict(data[-1])
    assert (model.ratings, model.history, model.weights) == state
    assert FormLogisticModel(max_iter=20).fit(train + [data[-1]]).weights != model.weights


def test_deterministic_weights_and_input_order():
    data = league(5, noisy=True)
    a = FormLogisticModel(max_iter=60).fit(data)
    b = FormLogisticModel(max_iter=60).fit(list(reversed(data)))
    assert a.weights == b.weights and a.means == b.means and a.stds == b.stds


def test_probabilities_valid():
    model = FormLogisticModel(max_iter=60).fit(league(5, noisy=True))
    for f in (league()[0], fx("u", 999, "X", "Y", 0, 0)):
        p = model.predict(f)
        assert isinstance(p, MappingProxyType) and tuple(p) == RESULTS
        assert all(0 < v < 1 for v in p.values()) and sum(p.values()) == pytest.approx(1.0)


def test_directional_sanity():
    model = FormLogisticModel(l2=0.01).fit(league(20, noisy=True))
    strong = model.predict(fx("a", 999, "A", "C", 0, 0))
    weak = model.predict(fx("b", 999, "C", "A", 0, 0))
    assert strong["home"] > weak["home"] and strong["away"] < weak["away"]


def test_large_l2_shrinks_weights():
    data = league(8, noisy=True)
    assert weight_norm(FormLogisticModel(l2=10.0).fit(data)) < weight_norm(
        FormLogisticModel(l2=0.01).fit(data))


def test_tune_and_report():
    data = league(14, noisy=True)
    vs, ts = T0 + timedelta(days=100), T0 + timedelta(days=140)
    train = [f for f in data if f.kickoff < vs]
    valid = [f for f in data if vs <= f.kickoff < ts]
    best = tune_form(train, valid, [result_of(f) for f in valid])
    report = qualify_form_football(data, vs, ts, resamples=100)
    assert report["selected"]["l2"] == best["params"]["l2"] in (0.01, 0.1, 1.0)
    assert report["selected"]["validation_log_loss"] == pytest.approx(best["score"])
    assert report["selected"]["gamma"] in GAMMAS
    assert report["exploratory_reused_test"] is True and "promot" in report["note"]
    assert set(report["models"]) == {"frequency", "form_logistic", "form_logistic_calibrated"}
    for name, m in report["models"].items():
        assert m["test"]["reliability"] and m["validation"]["n"] == len(valid)
    for c in report["comparisons"].values():
        assert c["promoted"] is False and c["brier_difference_bootstrap"]["resamples"] == 100
    with pytest.raises(FootballError):
        qualify_form_football(data, vs, T0 + timedelta(days=9999))
