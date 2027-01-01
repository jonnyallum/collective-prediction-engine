"""CPE-03h constrained Elo + Dixon-Coles ensemble with temperature + shrinkage (stdlib only)."""
import math
from dataclasses import dataclass, field
from itertools import product

from .metrics import MetricError, log_loss, validate_probabilities

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
GAMMAS = tuple(round(0.5 + 0.1 * i, 2) for i in range(11))  # 0.5 .. 1.5
ALPHAS = tuple(round(0.05 * i, 2) for i in range(9))  # 0.0 .. 0.4
_TIE = 1e-12


def _grid(values, lo, hi, name):
    vals = tuple(values)
    if not vals or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or not lo(v) or not hi(v) for v in vals):
        raise MetricError(f"invalid {name} grid")
    return tuple(float(v) for v in vals)  # grid order is the tie-break order


@dataclass(frozen=True)
class EnsembleCalibrator:
    """p = shrink(temper((1-w)*elo + w*dc)); (w, gamma, alpha) chosen on validation log loss only."""
    weights: tuple = WEIGHTS
    gammas: tuple = GAMMAS
    alphas: tuple = ALPHAS
    w: float = field(default=None, init=False)
    gamma: float = field(default=None, init=False)
    alpha: float = field(default=None, init=False)
    validation_log_loss: float = field(default=None, init=False)
    labels: tuple = field(default=None, init=False)
    base_rates: tuple = field(default=None, init=False)

    def __post_init__(self):
        object.__setattr__(self, "weights", _grid(self.weights, lambda v: v >= 0, lambda v: v <= 1,
                                                  "weight"))
        object.__setattr__(self, "gammas", _grid(self.gammas, lambda v: v > 0, lambda v: True,
                                                 "gamma"))
        object.__setattr__(self, "alphas", _grid(self.alphas, lambda v: v >= 0, lambda v: v <= 1,
                                                 "alpha"))

    def _vec(self, probs):
        vec = validate_probabilities(probs, self.labels)
        total = math.fsum(vec)
        return tuple(v / total for v in vec)

    def _combine(self, elo, dc, w, gamma, alpha):
        blend = [(1 - w) * e + w * d for e, d in zip(elo, dc)]
        powered = [p ** gamma for p in blend]
        total = math.fsum(powered)
        return {lab: (1 - alpha) * p / total + alpha * b
                for lab, p, b in zip(self.labels, powered, self.base_rates)}

    def fit(self, elo_preds, dc_preds, actuals, labels, base_rates):
        """Select (w, gamma, alpha) on validation data; the earliest grid point wins ties."""
        if self.w is not None:
            raise MetricError("calibrator is already fitted; it is never refit")
        labels = tuple(labels)
        rates = validate_probabilities(base_rates, labels)
        elo_preds, dc_preds, actuals = tuple(elo_preds), tuple(dc_preds), tuple(actuals)
        if not actuals or not (len(elo_preds) == len(dc_preds) == len(actuals)):
            raise MetricError("predictions and actuals must be non-empty and equal length")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "base_rates", tuple(rates))
        elo = [self._vec(p) for p in elo_preds]
        dc = [self._vec(p) for p in dc_preds]
        best, best_ll = None, math.inf
        for w, gamma, alpha in product(self.weights, self.gammas, self.alphas):
            ll = log_loss([self._combine(e, d, w, gamma, alpha) for e, d in zip(elo, dc)],
                          actuals, labels)
            if ll < best_ll - _TIE:
                best, best_ll = (w, gamma, alpha), ll
        for name, value in zip(("w", "gamma", "alpha"), best):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "validation_log_loss", best_ll)
        return self

    def predict(self, elo_probs, dc_probs):
        if self.w is None:
            raise MetricError("calibrator is not fitted")
        return self._combine(self._vec(elo_probs), self._vec(dc_probs), self.w, self.gamma,
                             self.alpha)

    def summary(self):
        return {"w": self.w, "gamma": self.gamma, "alpha": self.alpha,
                "validation_log_loss": self.validation_log_loss,
                "base_rates": dict(zip(self.labels, self.base_rates)),
                "grids": {"w": list(self.weights), "gamma": list(self.gammas),
                          "alpha": list(self.alphas)}}
