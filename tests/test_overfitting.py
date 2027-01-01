import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    OverfittingError, probability_of_backtest_overfitting as pbo, validate_trial_returns,
)

KEYS = {"pbo", "n_trials", "n_observations", "n_blocks", "n_combinations",
        "logit_min", "logit_max", "logit_mean"}
GOOD = [[0.01, 0.02, 0.03, 0.04], [0.02, 0.01, 0.0, 0.03]]
BASE = [0.02, 0.03, 0.01, 0.04, 0.02, 0.05, 0.01, 0.03]


def test_error_hierarchy():
    assert issubclass(OverfittingError, ValueError)


def test_validate_returns_tuples_of_floats():
    out = validate_trial_returns(iter([iter([1, 0, 0.5, -0.5]), (0.1, 0.2, 0.3, 0.4)]))
    assert out == ((1.0, 0.0, 0.5, -0.5), (0.1, 0.2, 0.3, 0.4))
    assert all(isinstance(v, float) for row in out for v in row)


@pytest.mark.parametrize("bad", [
    "abcd", b"abcd", 5, None,
    [GOOD[0]],
    [],
    ["abcd", "efgh"],
    [GOOD[0], 5],
    [GOOD[0], [0.1, 0.2, 0.3]],
    [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
    [GOOD[0], [0.1, 0.2, 0.3, 0.4, 0.5]],
    [GOOD[0], [0.1, 0.2, 0.3, float("nan")]],
    [GOOD[0], [0.1, 0.2, 0.3, float("inf")]],
    [GOOD[0], [0.1, 0.2, 0.3, -1.0]],
    [GOOD[0], [0.1, 0.2, 0.3, -2]],
    [GOOD[0], [0.1, 0.2, 0.3, True]],
    [GOOD[0], [0.1, 0.2, 0.3, "0.1"]],
    [GOOD[0], [0.1, 0.2, 0.3, None]],
    [GOOD[0], [0.1, 0.2, 0.3, 10 ** 400]],
])
def test_validate_rejects(bad):
    with pytest.raises(OverfittingError):
        validate_trial_returns(bad)


@pytest.mark.parametrize("n_blocks", [True, 4.0, "4", None, 2, 6, 5, 18, 0, -4, 8])
def test_bad_n_blocks(n_blocks):
    with pytest.raises(OverfittingError):
        pbo(GOOD, n_blocks=n_blocks)


def test_t_not_divisible_by_blocks():
    rows = [BASE + [0.01], BASE[::-1] + [0.02]]
    with pytest.raises(OverfittingError):
        pbo(rows, n_blocks=4)


def test_dominant_trial_has_zero_pbo():
    rows = [[v + 0.01 for v in BASE], list(BASE), [v - 0.01 for v in BASE]]
    r = pbo(rows, n_blocks=4)
    assert r["pbo"] == 0.0
    assert r["n_combinations"] == 6
    assert r["logit_min"] == pytest.approx(math.log(3))
    assert r["logit_max"] == pytest.approx(math.log(3))


def test_identical_trials_have_pbo_one():
    rows = [list(BASE)] * 3
    r = pbo(rows, n_blocks=4)
    assert r["pbo"] == 1.0
    assert r["logit_min"] == 0.0 and r["logit_max"] == 0.0 and r["logit_mean"] == 0.0


def test_hand_computed_pbo():
    rows = [[0.05, 0.01, 0.04, 0.01], [0.02, 0.02, 0.02, 0.02]]
    r = pbo(rows, n_blocks=4)
    assert r["pbo"] == pytest.approx(1 / 3)
    assert r["n_combinations"] == 6
    assert r["n_trials"] == 2 and r["n_observations"] == 4 and r["n_blocks"] == 4
    assert r["logit_min"] == pytest.approx(-math.log(2))
    assert r["logit_max"] == pytest.approx(math.log(2))
    assert r["logit_mean"] == pytest.approx(math.log(2) / 3)


def test_combination_counts():
    rows = [[0.01 * ((i * j) % 5) for j in range(16)] for i in range(1, 4)]
    assert pbo(rows, n_blocks=4)["n_combinations"] == 6
    assert pbo(rows, n_blocks=8)["n_combinations"] == 70
    assert pbo(rows, n_blocks=16)["n_combinations"] == 12870


def test_ties_select_lowest_index_and_average_rank():
    a = [0.01, 0.03, 0.05, 0.0]
    b = [0.03, 0.01, 0.0, 0.0]
    r = pbo([a, b], n_blocks=4)
    assert r["pbo"] == pytest.approx(0.5)
    assert r["logit_min"] == pytest.approx(-math.log(2))
    assert r["logit_max"] == pytest.approx(math.log(2))
    assert r["logit_mean"] == pytest.approx(0.0, abs=1e-12)


def test_block_size_greater_than_one():
    a = [0.01, 0.03, 0.05, 0.0]
    b = [0.03, 0.01, 0.0, 0.0]
    doubled = [[v for v in row for _ in range(2)] for row in (a, b)]
    assert pbo(doubled, n_blocks=4)["pbo"] == pytest.approx(0.5)


def test_deterministic_and_keys():
    rows = [[((i + 3) * (j + 7)) % 11 / 100 for j in range(24)] for i in range(5)]
    first = pbo(rows, n_blocks=8)
    assert first == pbo(rows, n_blocks=8)
    assert set(first) == KEYS
    assert 0.0 <= first["pbo"] <= 1.0
    assert first["n_combinations"] == 70
