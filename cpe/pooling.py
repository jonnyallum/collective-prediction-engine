"""CPE-08 market-model probability pooling: weighted log pool and training-only weight selection."""
import math

from .racing import (
    RaceForecast,
    RaceResult,
    RacingError,
    _index,
    _real,
    validate_race_probabilities,
)

DEFAULT_GRID = tuple(i / 20 for i in range(21))


def _weight(value, what="market_weight"):
    w = _real(value, what)
    if not 0.0 <= w <= 1.0:
        raise RacingError(f"{what} must be in [0, 1]")
    return w


def _term(exponent, p):
    if exponent == 0:
        return 0.0
    if p == 0:
        return -math.inf
    return exponent * math.log(p)


def log_pool(model_probs, market_probs, market_weight):
    model = validate_race_probabilities(model_probs)
    market = validate_race_probabilities(market_probs)
    if set(model) != set(market):
        raise RacingError("model and market runner sets differ")
    w = _weight(market_weight)
    if w == 0.0:
        return dict(model)
    if w == 1.0:
        return dict(market)
    scores = {name: _term(1.0 - w, model[name]) + _term(w, market[name]) for name in model}
    top = max(scores.values())
    if top == -math.inf:
        raise RacingError("pooled probabilities have no positive mass")
    weights = {name: math.exp(s - top) for name, s in scores.items()}
    total = math.fsum(weights.values())
    return {name: v / total for name, v in weights.items()}


def _grid(grid):
    if grid is None:
        return list(DEFAULT_GRID)
    if isinstance(grid, (str, bytes)):
        raise RacingError("grid must be an iterable of weights")
    try:
        values = [_weight(v, "grid weight") for v in grid]
    except TypeError:
        raise RacingError("grid must be an iterable of weights") from None
    if not values:
        raise RacingError("grid must be non-empty")
    if len(set(values)) != len(values):
        raise RacingError("grid weights must be unique")
    return values


def fit_market_weight(model_forecasts, market_forecasts, results, grid=None):
    weights = _grid(grid)
    models = _index(model_forecasts, RaceForecast, "model forecasts")
    markets = _index(market_forecasts, RaceForecast, "market forecasts")
    outcomes = _index(results, RaceResult, "results")
    if not (set(models) == set(markets) == set(outcomes)):
        bad = sorted((set(models) | set(markets) | set(outcomes)) - (set(models) & set(markets) & set(outcomes)))
        raise RacingError(f"race_ids without one-to-one model/market/results match: {bad}")

    abandoned = 0
    scored = []
    for race_id in sorted(models):
        m, k, r = models[race_id], markets[race_id], outcomes[race_id]
        if not (m.off_time == k.off_time == r.off_time):
            raise RacingError(f"off_time mismatch for race {race_id!r}")
        if m.cutoff != k.cutoff:
            raise RacingError(f"cutoff mismatch for race {race_id!r}")
        if m.issued_at != k.issued_at:
            raise RacingError(f"issued_at mismatch for race {race_id!r}")
        if set(m.probabilities) != set(k.probabilities):
            raise RacingError(f"runner sets differ for race {race_id!r}")
        if r.status == "ABANDONED":
            abandoned += 1
            continue
        if r.winner not in m.probabilities:
            raise RacingError(f"winner {r.winner!r} not among runners of race {race_id!r}")
        scored.append((m.probabilities, k.probabilities, r.winner))
    if not scored:
        raise RacingError("no scored races")

    best_loss, best_weight = math.inf, None
    for w in weights:
        losses = []
        for mp, kp, winner in scored:
            p = log_pool(mp, kp, w)[winner]
            losses.append(-math.log(p) if p > 0 else math.inf)
        loss = math.fsum(losses) / len(losses) if math.inf not in losses else math.inf
        if best_weight is None or loss < best_loss or (loss == best_loss and w > best_weight):
            best_loss, best_weight = loss, w
    if not math.isfinite(best_loss):
        raise RacingError("no candidate weight gives finite log loss")
    return {
        "market_weight": best_weight,
        "n": len(scored),
        "abandoned_count": abandoned,
        "mean_log_loss": best_loss,
    }
