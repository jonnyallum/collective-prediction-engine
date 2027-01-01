"""CPE-03b validation-only shrinkage calibration toward train base rates (stdlib only)."""
import math

from .metrics import MetricError, log_loss, validate_probabilities

ALPHAS = tuple(i / 100 for i in range(51))  # 0.00 .. 0.50 step 0.01
_TIE = 1e-12


class ShrinkageCalibrator:
    """Blend (1 - alpha) * p + alpha * base_rates; alpha is chosen on validation log loss only."""

    def __init__(self, base_rates, alphas=ALPHAS):
        self.base_rates = dict(base_rates)
        self.labels = tuple(self.base_rates)
        validate_probabilities(self.base_rates, self.labels)
        alphas = tuple(alphas)
        if not alphas or any(isinstance(a, bool) or not isinstance(a, (int, float))
                             or not 0.0 <= a <= 1.0 for a in alphas):
            raise MetricError("alphas must be a non-empty grid of numbers in [0, 1]")
        self.alphas = tuple(sorted(set(float(a) for a in alphas)))
        self.alpha = None
        self.validation_log_loss = None

    def _blend(self, vec, alpha):
        return {lab: (1 - alpha) * p + alpha * self.base_rates[lab]
                for lab, p in zip(self.labels, vec)}

    def _normalized(self, probs):
        vec = validate_probabilities(probs, self.labels)
        total = math.fsum(vec)
        return tuple(v / total for v in vec)

    def fit(self, predictions, actuals, labels):
        """Select alpha on validation data; the smaller alpha wins ties. Fits once only."""
        if self.alpha is not None:
            raise MetricError("calibrator is already fitted; it is never refit")
        if tuple(labels) != self.labels:
            raise MetricError("labels must match the base-rate labels")
        vecs = [self._normalized(p) for p in predictions]
        best_alpha, best_ll = None, math.inf
        for alpha in self.alphas:
            ll = log_loss([self._blend(v, alpha) for v in vecs], actuals, self.labels)
            if ll < best_ll - _TIE:
                best_alpha, best_ll = alpha, ll
        self.alpha, self.validation_log_loss = best_alpha, best_ll
        return self

    def predict_probs(self, probs):
        if self.alpha is None:
            raise MetricError("calibrator is not fitted")
        return self._blend(self._normalized(probs), self.alpha)

    def summary(self):
        return {"alpha": self.alpha, "validation_log_loss": self.validation_log_loss,
                "base_rates": dict(self.base_rates),
                "alpha_grid": {"min": self.alphas[0], "max": self.alphas[-1],
                               "points": len(self.alphas)}}
