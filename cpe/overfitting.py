"""Probability of Backtest Overfitting via CSCV (docs/CPE-11-PROTOCOL.md). Research tooling only."""
import itertools
import math
import numbers

__all__ = ["OverfittingError", "probability_of_backtest_overfitting", "validate_trial_returns"]


class OverfittingError(ValueError):
    pass


def _as_sequence(obj, what):
    if isinstance(obj, (str, bytes, bytearray)):
        raise OverfittingError(f"{what} must not be str/bytes")
    try:
        return tuple(obj)
    except TypeError:
        raise OverfittingError(f"{what} must be iterable") from None


def validate_trial_returns(returns_by_trial):
    trials = _as_sequence(returns_by_trial, "returns_by_trial")
    if len(trials) < 2:
        raise OverfittingError("at least 2 trials required")
    out = []
    for i, series in enumerate(trials):
        row = _as_sequence(series, f"trial {i}")
        if len(row) < 4:
            raise OverfittingError(f"trial {i} needs at least 4 observations")
        if out and len(row) != len(out[0]):
            raise OverfittingError(f"trial {i} length differs from trial 0")
        vals = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise OverfittingError(f"trial {i} has a non-real or bool value")
            try:
                f = float(v)
            except (OverflowError, ValueError):
                raise OverfittingError(f"trial {i} has an unrepresentable value") from None
            if not math.isfinite(f) or f <= -1.0:
                raise OverfittingError(f"trial {i} has a non-finite value or return <= -1")
            vals.append(f)
        out.append(tuple(vals))
    return tuple(out)


def probability_of_backtest_overfitting(returns_by_trial, n_blocks=8):
    data = validate_trial_returns(returns_by_trial)
    n_trials = len(data)
    t = len(data[0])
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int):
        raise OverfittingError("n_blocks must be an int")
    if n_blocks % 2 or not 4 <= n_blocks <= 16:
        raise OverfittingError("n_blocks must be even with 4 <= n_blocks <= 16")
    if t % n_blocks:
        raise OverfittingError("n_observations must be divisible by n_blocks")
    size = t // n_blocks
    scores = [
        [math.fsum(row[b * size:(b + 1) * size]) / size for b in range(n_blocks)]
        for row in data
    ]
    half = n_blocks // 2
    logits = []
    for is_blocks in itertools.combinations(range(n_blocks), half):
        chosen = set(is_blocks)
        oos_blocks = [b for b in range(n_blocks) if b not in chosen]
        is_scores = [math.fsum(s[b] for b in is_blocks) / half for s in scores]
        oos_scores = [math.fsum(s[b] for b in oos_blocks) / half for s in scores]
        sel = 0
        for j in range(1, n_trials):
            if is_scores[j] > is_scores[sel]:
                sel = j
        target = oos_scores[sel]
        less = sum(1 for v in oos_scores if v < target)
        ties = sum(1 for j, v in enumerate(oos_scores) if j != sel and v == target)
        rank = 1 + less + 0.5 * ties
        omega = rank / (n_trials + 1)
        logits.append(math.log(omega / (1.0 - omega)))
    return {
        "pbo": sum(1 for x in logits if x <= 0.0) / len(logits),
        "n_trials": n_trials,
        "n_observations": t,
        "n_blocks": n_blocks,
        "n_combinations": len(logits),
        "logit_min": min(logits),
        "logit_max": max(logits),
        "logit_mean": math.fsum(logits) / len(logits),
    }
