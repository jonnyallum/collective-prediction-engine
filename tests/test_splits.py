import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import SplitError, walk_forward_splits  # noqa: E402


def test_error_hierarchy():
    assert issubclass(SplitError, ValueError)


@pytest.mark.parametrize("kwargs", [
    dict(n_observations="10", train_size=3, test_size=2),
    dict(n_observations=10.0, train_size=3, test_size=2),
    dict(n_observations=10, train_size=3.0, test_size=2),
    dict(n_observations=10, train_size=3, test_size=None),
    dict(n_observations=10, train_size=3, test_size=2, step_size="2"),
    dict(n_observations=10, train_size=3, test_size=2, step_size=2.0),
    dict(n_observations=10, train_size=3, test_size=2, purge=1.0),
    dict(n_observations=10, train_size=3, test_size=2, purge="1"),
    dict(n_observations=True, train_size=3, test_size=2),
    dict(n_observations=10, train_size=True, test_size=2),
    dict(n_observations=10, train_size=3, test_size=True),
    dict(n_observations=10, train_size=3, test_size=2, step_size=True),
    dict(n_observations=10, train_size=3, test_size=2, purge=False),
    dict(n_observations=-1, train_size=3, test_size=2),
    dict(n_observations=10, train_size=0, test_size=2),
    dict(n_observations=10, train_size=-3, test_size=2),
    dict(n_observations=10, train_size=3, test_size=0),
    dict(n_observations=10, train_size=3, test_size=-2),
    dict(n_observations=10, train_size=3, test_size=2, purge=-1),
    dict(n_observations=10, train_size=3, test_size=3, step_size=2),
    dict(n_observations=10, train_size=3, test_size=2, step_size=1),
    dict(n_observations=10, train_size=3, test_size=2, step_size=0),
    dict(n_observations=10, train_size=3, test_size=2, expanding=1),
    dict(n_observations=10, train_size=3, test_size=2, expanding=None),
    dict(n_observations=10, train_size=3, test_size=2, expanding="yes"),
])
def test_validation_errors(kwargs):
    with pytest.raises(SplitError):
        walk_forward_splits(**kwargs)


def test_insufficient_data_returns_empty_tuple():
    assert walk_forward_splits(0, 3, 2) == ()
    assert walk_forward_splits(4, 3, 2) == ()
    assert walk_forward_splits(5, 3, 2, purge=1) == ()
    assert walk_forward_splits(5, 3, 2, purge=1, expanding=True) == ()


def test_exact_boundary_single_fold():
    assert walk_forward_splits(5, 3, 2) == (((0, 1, 2), (3, 4)),)


def test_exact_rolling_with_purge():
    out = walk_forward_splits(12, 4, 2, purge=1)
    assert out == (
        ((0, 1, 2, 3), (5, 6)),
        ((2, 3, 4, 5), (7, 8)),
        ((4, 5, 6, 7), (9, 10)),
    )


def test_exact_rolling_no_purge():
    assert walk_forward_splits(7, 3, 2) == (
        ((0, 1, 2), (3, 4)),
        ((2, 3, 4), (5, 6)),
    )


def test_exact_expanding():
    out = walk_forward_splits(12, 4, 2, purge=1, expanding=True)
    assert out == (
        ((0, 1, 2, 3), (5, 6)),
        ((0, 1, 2, 3, 4, 5), (7, 8)),
        ((0, 1, 2, 3, 4, 5, 6, 7), (9, 10)),
    )


def test_default_step_equals_test_size():
    assert walk_forward_splits(13, 4, 3, purge=1) == walk_forward_splits(
        13, 4, 3, step_size=3, purge=1)


def test_custom_step_leaves_gaps_between_tests():
    out = walk_forward_splits(14, 3, 2, step_size=4)
    assert out == (
        ((0, 1, 2), (3, 4)),
        ((4, 5, 6), (7, 8)),
        ((8, 9, 10), (11, 12)),
    )
    assert [t[0] for _, t in out] == [3, 7, 11]


def test_returns_tuples_of_ints():
    out = walk_forward_splits(10, 3, 2, purge=1)
    assert isinstance(out, tuple)
    for fold in out:
        assert isinstance(fold, tuple) and len(fold) == 2
        for idx in fold:
            assert isinstance(idx, tuple)
            assert all(type(i) is int for i in idx)
            assert list(idx) == sorted(idx)


GRID = list(product(range(0, 25, 4), (1, 3, 5), (1, 2, 4), (None, 3, 6),
                    (0, 1, 3), (False, True)))


def _folds():
    for n, tr, te, st, pu, ex in GRID:
        if st is not None and st < te:
            continue
        yield n, tr, te, st, pu, ex, walk_forward_splits(n, tr, te, st, pu, ex)


def test_test_windows_non_overlapping_and_ordered():
    for n, tr, te, st, pu, ex, folds in _folds():
        prev_end = -1
        for _, test in folds:
            assert len(test) == te
            assert test[0] > prev_end
            prev_end = test[-1]


def test_train_test_disjoint_ordered_and_purged():
    for n, tr, te, st, pu, ex, folds in _folds():
        for train, test in folds:
            assert train and test
            assert set(train).isdisjoint(test)
            assert max(train) < min(test)
            assert min(test) - max(train) - 1 >= pu
            assert min(test) - max(train) - 1 == pu
            assert min(train) >= 0 and max(test) < n
            if ex:
                assert train[0] == 0
            else:
                assert len(train) == tr


def test_fold_count_matches_rule():
    for n, tr, te, st, pu, ex, folds in _folds():
        step = te if st is None else st
        expected = 0
        start = tr + pu
        while start + te <= n:
            expected += 1
            start += step
        assert len(folds) == expected
