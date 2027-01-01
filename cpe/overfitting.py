"""CPE-11 Probability of Backtest Overfitting via CSCV (stdlib only)."""
import math
from itertools import combinations
from numbers import Real


class OverfittingError(ValueError):
    pass


def validate_trial_returns(returns_by_trial):
    if isinstance(returns_by_trial, (str, bytes, bytearray)):
        raise OverfittingError("returns_by_trial must not be a string or bytes")
    try:
        trials = list(returns_by_trial)
    except TypeError:
        raise OverfittingError("returns_by_trial must be iterable") from None
    if len(trials) < 2:
        raise OverfittingError("at least 2 trials are required")
    out = []
    for i, series in enumerate(trials):
        if isinstance(series, (str, bytes, bytearray)):
            raise OverfittingError(f"trial {i} must not be a string or bytes")
        try:
            values = list(series)
        except TypeError:
            raise OverfittingError(f"trial {i} must be iterable") from None
        if len(values) < 4:
            raise OverfittingError(f"trial {i} needs at least 4 observations")
        if out and len(values) != len(out[0]):
            raise OverfittingError(f"trial {i} length differs from trial 0")
        clean = []
        for j, v in enumerate(values):
            if isinstance(v, bool) or not isinstance(v, Real):
                raise OverfittingError(f"trial {i} value {j} is not a real number")
            f = float(v)
            if not math.isfinite(f):
                raise OverfittingError(f"trial {i} value {j} is not finite")
            if f <= -1.0:
                raise OverfittingError(f"trial {i} value {j} must be > -1")
            clean.append(f)
        out.append(tuple(clean))
    return tuple(out)


def probability_of_backtest_overfitting(returns_by_trial, n_blocks=8):
    trials = validate_trial_returns(returns_by_trial)
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int):
        raise OverfittingError("n_blocks must be an int")
    if n_blocks % 2 or not 4 <= n_blocks <= 16:
        raise OverfittingError("n_blocks must be even and within 4..16")
    n = len(trials)
    t = len(trials[0])
    if t % n_blocks:
        raise OverfittingError("n_observations must be divisible by n_blocks")
    size = t // n_blocks
    half = n_blocks // 2
    scores = [
        [math.fsum(s[b * size:(b + 1) * size]) / size for b in range(n_blocks)]
        for s in trials
    ]
    logits = []
    for is_blocks in combinations(range(n_blocks), half):
        chosen = set(is_blocks)
        oos_blocks = [b for b in range(n_blocks) if b not in chosen]
        is_scores = [math.fsum(sc[b] for b in is_blocks) / half for sc in scores]
        oos_scores = [math.fsum(sc[b] for b in oos_blocks) / half for sc in scores]
        sel = 0
        for j in range(1, n):
            if is_scores[j] > is_scores[sel]:
                sel = j
        target = oos_scores[sel]
        less = sum(1 for v in oos_scores if v < target)
        ties = sum(1 for j, v in enumerate(oos_scores) if j != sel and v == target)
        rank = 1 + less + 0.5 * ties
        # ln(omega / (1 - omega)) with omega = rank / (n + 1), written to avoid rounding
        logits.append(math.log(rank / (n + 1 - rank)))
    return {
        "pbo": sum(1 for x in logits if x <= 0) / len(logits),
        "n_trials": n,
        "n_observations": t,
        "n_blocks": n_blocks,
        "n_combinations": len(logits),
        "logit_min": min(logits),
        "logit_max": max(logits),
        "logit_mean": math.fsum(logits) / len(logits),
    }
