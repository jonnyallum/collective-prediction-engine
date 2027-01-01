"""CPE-03b validation-only shrinkage calibration toward base rates (stdlib only)."""
import math
from numbers import Real

from .metrics import MetricError, log_loss, validate_probabilities

DEFAULT_ALPHAS = tuple(k / 100 for k in range(51))


class CalibrationError(ValueError):
    pass


class ShrinkageCalibrator:
    """Blend (1 - alpha) * p + alpha * base_rates; alpha chosen on validation log loss only."""

    def __init__(self, base_rates, alphas=DEFAULT_ALPHAS):
        try:
            self._labels = tuple(base_rates)
            self._base = validate_probabilities(base_rates, self._labels)
        except (MetricError, TypeError) as e:
            raise CalibrationError(f"invalid base_rates: {e}") from None
        alphas = tuple(alphas)
        if not alphas or any(isinstance(a, bool) or not isinstance(a, Real)
                             or not math.isfinite(a) or not 0 <= a <= 1 for a in alphas):
            raise CalibrationError("alphas must be a non-empty grid of finite values in [0, 1]")
        self._alphas = tuple(sorted({float(a) for a in alphas}))
        self._alpha = None
        self._validation_log_loss = None

    @property
    def labels(self):
        return self._labels

    @property
    def base_rates(self):
        return dict(zip(self._labels, self._base))

    @property
    def alphas(self):
        return self._alphas

    @property
    def alpha(self):
        return self._alpha

    @property
    def validation_log_loss(self):
        return self._validation_log_loss

    def _blend(self, vec, alpha):
        return {lab: (1.0 - alpha) * p + alpha * b
                for lab, p, b in zip(self._labels, vec, self._base)}

    def fit(self, predictions, actuals, labels):
        """Select alpha on validation data; ties resolve to the smaller alpha."""
        if set(labels) != set(self._labels) or len(tuple(labels)) != len(self._labels):
            raise CalibrationError("labels must match base_rates labels")
        vecs = [validate_probabilities(p, self._labels) for p in predictions]
        best = None
        for alpha in self._alphas:  # ascending, so strict < keeps the smaller alpha on ties
            ll = log_loss([self._blend(v, alpha) for v in vecs], actuals, self._labels)
            if best is None or ll < best[1]:
                best = (alpha, ll)
        self._alpha, self._validation_log_loss = best
        return self

    def predict_probs(self, probs):
        if self._alpha is None:
            raise CalibrationError("calibrator is not fitted")
        vec = validate_probabilities(probs, self._labels)
        out = self._blend(vec, self._alpha)
        total = math.fsum(out.values())
        return {lab: p / total for lab, p in out.items()}
