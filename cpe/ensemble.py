"""CPE-03h constrained Elo + Dixon-Coles ensemble with temperature + shrinkage (stdlib only)."""
import math
from dataclasses import dataclass, field

from .metrics import MetricError, log_loss, validate_probabilities

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
ENSEMBLE_GAMMAS = tuple(round(0.5 + 0.1 * i, 1) for i in range(11))  # 0.5 .. 1.5
ENSEMBLE_ALPHAS = tuple(round(0.05 * i, 2) for i in range(9))  # 0.0 .. 0.4
_TIE = 1e-12


def _vec(probs, labels):
    vec = validate_probabilities(probs, labels)
    total = math.fsum(vec)
    return tuple(v / total for v in vec)


@dataclass(frozen=True)
class EnsembleCalibrator:
    """Blend (1-w)*elo + w*dc, temperature gamma, then shrink alpha toward base rates.

    (w, gamma, alpha) is chosen on validation log loss only; grid order breaks ties.
    """
    weights: tuple = WEIGHTS
    gammas: tuple = ENSEMBLE_GAMMAS
    alphas: tuple = ENSEMBLE_ALPHAS
    weight: float = field(default=None, init=False)
    gamma: float = field(default=None, init=False)
    alpha: float = field(default=None, init=False)
    validation_log_loss: float = field(default=None, init=False)
    labels: tuple = field(default=None, init=False)
    base_rates: tuple = field(default=None, init=False)

    def _transform(self, elo, dc, w, gamma, alpha):
        blend = [(1 - w) * e + w * d for e, d in zip(elo, dc)]
        powered = [p ** gamma for p in blend]
        total = math.fsum(powered)
        return {lab: (1 - alpha) * p / total + alpha * b
                for lab, p, b in zip(self.labels, powered, self.base_rates)}

    def fit(self, elo_preds, dc_preds, actuals, labels, base_rates):
        """Select (w, gamma, alpha) on validation data only. Fits once; never refit."""
        if self.weight is not None:
            raise MetricError("calibrator is already fitted; it is never refit")
        labels = tuple(labels)
        elo_preds, dc_preds, actuals = list(elo_preds), list(dc_preds), list(actuals)
        if not actuals or not (len(elo_preds) == len(dc_preds) == len(actuals)):
            raise MetricError("predictions and actuals must be non-empty and equal length")
        if (any(isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(g)
                or g <= 0 for g in self.gammas)
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1
                       for x in self.weights + self.alphas)
                or not (self.weights and self.gammas and self.alphas)):
            raise MetricError("invalid weight, gamma or alpha grid")
        rates = _vec(base_rates, labels)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "base_rates", rates)
        elo_v = [_vec(p, labels) for p in elo_preds]
        dc_v = [_vec(p, labels) for p in dc_preds]
        best, best_ll = None, math.inf
        for w in self.weights:
            for gamma in self.gammas:
                for alpha in self.alphas:
                    ll = log_loss([self._transform(e, d, w, gamma, alpha)
                                   for e, d in zip(elo_v, dc_v)], actuals, labels)
                    if ll < best_ll - _TIE:
                        best, best_ll = (w, gamma, alpha), ll
        for name, val in zip(("weight", "gamma", "alpha"), best):
            object.__setattr__(self, name, float(val))
        object.__setattr__(self, "validation_log_loss", best_ll)
        return self

    def predict(self, elo_probs, dc_probs):
        if self.weight is None:
            raise MetricError("calibrator is not fitted")
        return self._transform(_vec(elo_probs, self.labels), _vec(dc_probs, self.labels),
                               self.weight, self.gamma, self.alpha)

    def summary(self):
        return {"weight": self.weight, "gamma": self.gamma, "alpha": self.alpha,
                "validation_log_loss": self.validation_log_loss,
                "base_rates": dict(zip(self.labels, self.base_rates)),
                "grid": {"weights": list(self.weights), "gammas": list(self.gammas),
                         "alphas": list(self.alphas)}}
