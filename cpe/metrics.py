"""Multiclass probabilistic forecast metrics (stdlib only, immutable records)."""
import math
from dataclasses import dataclass
from numbers import Real

_EPS = 1e-9
_LOG_FLOOR = 1e-15


class MetricError(ValueError):
    pass


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    n: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True)
class MetricReport:
    n: int
    brier: float
    log_loss: float
    accuracy: float
    ece: float
    reliability: tuple


def validate_probabilities(probs, labels):
    """Return probabilities as a tuple in `labels` order; reject invalid input."""
    labels = tuple(labels)
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise MetricError("labels need >=2 unique entries")
    try:
        keys = set(probs)
    except TypeError:
        raise MetricError("probabilities must be a mapping") from None
    if keys != set(labels):
        raise MetricError("probabilities must cover exactly the labels")
    vals = []
    for lab in labels:
        v = probs[lab]
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0:
            raise MetricError(f"invalid probability for {lab!r}")
        vals.append(float(v))
    if abs(math.fsum(vals) - 1.0) > _EPS:
        raise MetricError("probabilities must sum to 1")
    return tuple(vals)


def _rows(predictions, actuals, labels):
    predictions, actuals, labels = tuple(predictions), tuple(actuals), tuple(labels)
    if not predictions:
        raise MetricError("no predictions")
    if len(predictions) != len(actuals):
        raise MetricError("predictions and actuals differ in length")
    rows = []
    for p, a in zip(predictions, actuals):
        if a not in labels:
            raise MetricError(f"unknown actual label {a!r}")
        rows.append((validate_probabilities(p, labels), labels.index(a)))
    return rows


def _argmax(vec):
    return vec.index(max(vec))


def brier_score(predictions, actuals, labels):
    rows = _rows(predictions, actuals, labels)
    return math.fsum(
        math.fsum((p - (i == k)) ** 2 for i, p in enumerate(vec)) for vec, k in rows
    ) / len(rows)


def log_loss(predictions, actuals, labels):
    rows = _rows(predictions, actuals, labels)
    return math.fsum(-math.log(max(vec[k], _LOG_FLOOR)) for vec, k in rows) / len(rows)


def accuracy(predictions, actuals, labels):
    rows = _rows(predictions, actuals, labels)
    return sum(_argmax(vec) == k for vec, k in rows) / len(rows)


def reliability_bins(predictions, actuals, labels, n_bins=10):
    """Top-label reliability: equal-width confidence bins, last bin includes 1.0."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise MetricError("n_bins must be an int >= 1")
    rows = _rows(predictions, actuals, labels)
    groups = [[] for _ in range(n_bins)]
    for vec, k in rows:
        conf = max(vec)
        groups[min(int(conf * n_bins), n_bins - 1)].append((conf, _argmax(vec) == k))
    return tuple(
        ReliabilityBin(
            lower=b / n_bins,
            upper=(b + 1) / n_bins,
            n=len(g),
            mean_confidence=math.fsum(c for c, _ in g) / len(g) if g else 0.0,
            accuracy=sum(hit for _, hit in g) / len(g) if g else 0.0,
        )
        for b, g in enumerate(groups)
    )


def expected_calibration_error(predictions, actuals, labels, n_bins=10):
    bins = reliability_bins(predictions, actuals, labels, n_bins)
    total = sum(b.n for b in bins)
    return math.fsum(b.n / total * abs(b.accuracy - b.mean_confidence) for b in bins)


def evaluate(predictions, actuals, labels, n_bins=10):
    predictions, actuals = tuple(predictions), tuple(actuals)
    bins = reliability_bins(predictions, actuals, labels, n_bins)
    return MetricReport(
        n=len(predictions),
        brier=brier_score(predictions, actuals, labels),
        log_loss=log_loss(predictions, actuals, labels),
        accuracy=accuracy(predictions, actuals, labels),
        ece=expected_calibration_error(predictions, actuals, labels, n_bins),
        reliability=bins,
    )
