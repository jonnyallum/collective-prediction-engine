import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    OverfittingError, probability_of_backtest_overfitting as pbo_fn,
    validate_trial_returns,
)

KEYS = {"pbo", "n_trials", "n_observations", "n_blocks", "n_combinations",
        "logit_min", "logit_max", "logit_mean"}


def test_error_hierarchy():
    assert issubclass(OverfittingError, ValueError)


def test_validate_returns_tuples():
    out = validate_trial_returns([[0, 1, 2, 3], iter([0.1, 0.2, 0.3, 0.4])])
    assert out == ((0.0, 1.0, 2.0, 3.0), (0.1, 0.2, 0.3, 0.4))
    assert all(isinstance(v, float) for s in out for v in s)


@pytest.mark.parametrize("bad", [
    "abcd", b"abcd", 5, None, [], [[0.1] * 4],
    ["abcd", "efgh"], [b"abcd", [0.1] * 4], [5, [0.1] * 4],
    [[0.1] * 3, [0.1] * 3], [[0.1] * 4, [0.1] * 5],
    [[0.1] * 4, [0.1, 0.1, 0.1, float("nan")]],
    [[0.1] * 4, [0.1, 0.1, 0.1, float("inf")]],
    [[0.1] * 4, [0.1, 0.1, 0.1, -1.0]],
    [[0.1] * 4, [0.1, 0.1, 0.1, -2]],
    [[0.1] * 4, [0.1, 0.1, 0.1, True]],
    [[0.1] * 4, [0.1, 0.1, 0.1, "0.1"]],
    [[0.1] * 4, [0.1, 0.1, 0.1, None]],
])
def test_validate_rejects(bad):
    with pytest.raises(OverfittingError):
        validate_trial_returns(bad)


@pytest.mark.parametrize("nb", [3, 5, 2, 18, 0, 8.0, True, "8", None, 6])
def test_bad_n_blocks(nb):
    data = [[0.01] * 8, [0.02] * 8]
    with pytest.raises(OverfittingError):
        pbo_fn(data, n_blocks=nb)


def test_observations_must_divide():
    with pytest.raises(OverfittingError):
        pbo_fn([[0.01] * 10, [0.02] * 10], n_blocks=4)


def test_dominant_trial_pbo_zero():
    good = [0.05, 0.04, 0.06, 0.05, 0.07, 0.05, 0.04, 0.06]
    bad = [0.01, 0.0, 0.02, 0.01, -0.01, 0.0, 0.01, 0.02]
    worse = [-0.01, -0.02, 0.0, -0.01, -0.03, -0.01, 0.0, -0.02]
    res = pbo_fn([bad, good, worse], n_blocks=4)
    assert res["pbo"] == 0.0
    assert res["n_combinations"] == 6
    assert res["logit_min"] == pytest.approx(math.log(3))
    assert res["logit_max"] == pytest.approx(math.log(3))


def test_identical_trials_pbo_one():
    s = [0.01, 0.03, -0.02, 0.04, 0.0, 0.02, -0.01, 0.01]
    res = pbo_fn([s, list(s), list(s)], n_blocks=8)
    assert res["pbo"] == 1.0
    assert res["n_combinations"] == 70
    # selected is trial 0, ties with 2 others: rank = 1 + 0.5 * 2 = 2, omega = 0.5
    assert res["logit_min"] == res["logit_max"] == res["logit_mean"] == 0.0


def test_hand_computed_tie_example():
    a = [0.01, 0.03, 0.05, 0.0]
    b = [0.03, 0.01, 0.0, 0.0]
    res = pbo_fn([a, b], n_blocks=4)
    ln2 = math.log(2)
    assert set(res) == KEYS
    assert res["pbo"] == 0.5
    assert res["n_trials"] == 2
    assert res["n_observations"] == 4
    assert res["n_blocks"] == 4
    assert res["n_combinations"] == 6
    assert res["logit_min"] == pytest.approx(-ln2)
    assert res["logit_max"] == pytest.approx(ln2)
    assert res["logit_mean"] == pytest.approx(ln2 / 6)
    assert res["logit_mean"] != pytest.approx(0.0)


def test_lower_index_selected_on_exact_is_tie():
    a = [0.01, 0.03, 0.05, 0.0]
    b = [0.03, 0.01, 0.0, 0.0]
    # swapping order changes which trial wins the tied split (0,1)
    r1 = pbo_fn([a, b], n_blocks=4)
    r2 = pbo_fn([b, a], n_blocks=4)
    assert r1["pbo"] == 0.5
    assert r2["pbo"] == pytest.approx(4 / 6)
    # with b first, split (0,1) selects b, whose OOS (0) is below a's: logit -ln2
    assert r2["logit_min"] == pytest.approx(-math.log(2))
    assert r2["logit_mean"] != pytest.approx(r1["logit_mean"])


def test_deterministic_and_input_types():
    data = [[0.01 * ((i * j) % 7 - 3) for j in range(16)] for i in range(1, 5)]
    r1 = pbo_fn(data, n_blocks=8)
    r2 = pbo_fn(tuple(tuple(s) for s in data), n_blocks=8)
    assert r1 == r2
    assert set(r1) == KEYS
    assert r1["n_combinations"] == 70
    assert 0.0 <= r1["pbo"] <= 1.0
    assert data == [[0.01 * ((i * j) % 7 - 3) for j in range(16)] for i in range(1, 5)]
