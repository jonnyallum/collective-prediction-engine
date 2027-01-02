"""Purged chronological walk-forward index splits (CPE-13). Stdlib only."""
from __future__ import annotations


class SplitError(ValueError):
    pass


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SplitError(f"{name} must be a non-bool int")
    if value < minimum:
        raise SplitError(f"{name} must be >= {minimum}")
    return value


def walk_forward_splits(
    n_observations: int,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    purge: int = 0,
    expanding: bool = False,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    n = _check_int("n_observations", n_observations, 0)
    train = _check_int("train_size", train_size, 1)
    test = _check_int("test_size", test_size, 1)
    step = test if step_size is None else _check_int("step_size", step_size, 1)
    if step < test:
        raise SplitError("step_size must be >= test_size")
    gap = _check_int("purge", purge, 0)
    if not isinstance(expanding, bool):
        raise SplitError("expanding must be a bool")

    folds = []
    test_start = train + gap
    while test_start + test <= n:
        train_end = test_start - gap
        train_start = 0 if expanding else train_end - train
        folds.append((
            tuple(range(train_start, train_end)),
            tuple(range(test_start, test_start + test)),
        ))
        test_start += step
    return tuple(folds)
