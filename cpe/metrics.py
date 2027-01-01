"""Multiclass probabilistic-forecast metrics (stdlib only, immutable results)."""
import math
from collections.abc import Mapping
from dataclasses import dataclass

TOL = 1e-9
LOG_EPS = 1e-15  # probabilities are clipped to [LOG_EPS, 1] inside log loss


class MetricError(ValueError):
    pass


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    n: int
    mean_confidence: object  # float, or None when the bin is empty
    accuracy: object


@dataclass(frozen=True)
class MetricsReport:
    n: int
    brier: float
    log_loss: float
    accuracy: float
    ece: float
    reliability: tuple


def validate_probs(probs, classes):
    """Return probabilities as a tuple in `classes` order, or raise MetricError."""
    if not isinstance(probs, Mapping) or set(probs) != set(classes):
        raise MetricError("probabilities must cover exactly the classes")
    vals = []
    for c in classes:
        v = probs[c]
        if (isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or v < 0):
            raise MetricError(f"invalid probability for {c!r}")
        vals.append(float(v))
    if abs(math.fsum(vals) - 1.0) > TOL:
        raise MetricError("probabilities must sum to 1")
    return tuple(vals)


def evaluate(predictions, outcomes, classes, n_bins=10):
    """Brier (sum over classes), log loss, top-1 accuracy, reliability bins and ECE.

    Reliability bins are equal-width over top-class confidence; the last bin
    includes 1.0. ECE is the n-weighted mean |accuracy - confidence| over bins.
    """
    classes = tuple(classes)
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise MetricError("need >=2 unique classes")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise MetricError("n_bins must be an int >= 1")
    predictions, outcomes = list(predictions), list(outcomes)
    if len(predictions) != len(outcomes):
        raise MetricError("predictions and outcomes differ in length")
    n = len(predictions)
    if n == 0:
        raise MetricError("no samples")

    brier = loss = hits = 0.0
    bins = [[0, 0.0, 0] for _ in range(n_bins)]  # n, confidence sum, hit count
    for pred, actual in zip(predictions, outcomes):
        if actual not in classes:
            raise MetricError(f"unknown outcome {actual!r}")
        p = validate_probs(pred, classes)
        k = classes.index(actual)
        brier += sum((v - (i == k)) ** 2 for i, v in enumerate(p))
        loss -= math.log(max(p[k], LOG_EPS))
        conf = max(p)
        hit = p.index(conf) == k  # ties resolve to the first class in order
        hits += hit
        b = bins[min(int(conf * n_bins), n_bins - 1)]
        b[0] += 1
        b[1] += conf
        b[2] += hit

    reliability, ece = [], 0.0
    for i, (cnt, conf_sum, hit_sum) in enumerate(bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if cnt:
            conf, acc = conf_sum / cnt, hit_sum / cnt
            ece += cnt / n * abs(acc - conf)
            reliability.append(ReliabilityBin(lo, hi, cnt, conf, acc))
        else:
            reliability.append(ReliabilityBin(lo, hi, 0, None, None))
    return MetricsReport(n, brier / n, loss / n, hits / n, ece, tuple(reliability))
