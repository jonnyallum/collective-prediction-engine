"""CPE-04 collective aggregation of three specialists, selected on validation log loss only."""
import math
from dataclasses import dataclass, field
from itertools import product

from .ensemble import _grid
from .metrics import MetricError, log_loss, validate_probabilities

FAMILIES = ("linear", "log_pool")
CLIP = 1e-12
_TIE = 1e-12
_N = 3
GAMMAS = tuple(round(0.5 + 0.1 * i, 2) for i in range(11))  # 0.5 .. 1.5
ALPHAS = tuple(round(0.05 * i, 2) for i in range(7))  # 0.0 .. 0.30


def _simplex_weights():
    grid = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
    return tuple(grid) + ((1 / 3, 1 / 3, 1 / 3),)


WEIGHTS = _simplex_weights()


def _pool(family, vecs, w):
    if family == "linear":
        return [math.fsum(wi * v[k] for wi, v in zip(w, vecs)) for k in range(len(vecs[0]))]
    logs = [math.fsum(wi * math.log(max(v[k], CLIP)) for wi, v in zip(w, vecs))
            for k in range(len(vecs[0]))]
    top = max(logs)
    return [math.exp(x - top) for x in logs]


@dataclass(frozen=True)
class CollectiveAggregator:
    """p = shrink(temper(pool(specialists))); (family, weights, gamma, alpha) fit on validation."""
    families: tuple = FAMILIES
    weights: tuple = WEIGHTS
    gammas: tuple = GAMMAS
    alphas: tuple = ALPHAS
    family: str = field(default=None, init=False)
    w: tuple = field(default=None, init=False)
    gamma: float = field(default=None, init=False)
    alpha: float = field(default=None, init=False)
    validation_log_loss: float = field(default=None, init=False)
    labels: tuple = field(default=None, init=False)
    base_rates: tuple = field(default=None, init=False)

    def __post_init__(self):
        fams = tuple(self.families)
        if not fams or any(f not in FAMILIES for f in fams):
            raise MetricError("invalid family grid")
        ws = tuple(tuple(w) for w in self.weights)
        for w in ws:
            _grid(w, lambda v: v >= 0, lambda v: v <= 1, "weight")
            if len(w) != _N or abs(math.fsum(w) - 1) > 1e-9:
                raise MetricError("weights must be a 3-vector on the simplex")
        if not ws:
            raise MetricError("invalid weight grid")
        object.__setattr__(self, "families", fams)
        object.__setattr__(self, "weights", tuple(tuple(float(v) for v in w) for w in ws))
        object.__setattr__(self, "gammas", _grid(self.gammas, lambda v: v > 0, lambda v: True,
                                                 "gamma"))
        object.__setattr__(self, "alphas", _grid(self.alphas, lambda v: v >= 0, lambda v: v <= 1,
                                                 "alpha"))

    def _vec(self, probs):
        vec = validate_probabilities(probs, self.labels)
        total = math.fsum(vec)
        return tuple(v / total for v in vec)

    def _finish(self, pooled, gamma, alpha):
        powered = [p ** gamma for p in pooled]
        total = math.fsum(powered)
        return {lab: (1 - alpha) * p / total + alpha * b
                for lab, p, b in zip(self.labels, powered, self.base_rates)}

    def fit(self, specialist_preds, actuals, labels, base_rates):
        """Select on validation data only; the earliest candidate in grid order wins ties."""
        if self.family is not None:
            raise MetricError("aggregator is already fitted; it is never refit")
        labels = tuple(labels)
        rates = validate_probabilities(base_rates, labels)
        series, actuals = [tuple(s) for s in specialist_preds], tuple(actuals)
        if len(series) != _N or not actuals or any(len(s) != len(actuals) for s in series):
            raise MetricError("need 3 equal-length non-empty specialist series and actuals")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "base_rates", tuple(rates))
        rows = [[self._vec(s[i]) for s in series] for i in range(len(actuals))]
        best, best_ll = None, math.inf
        for family, w in product(self.families, self.weights):
            pooled = [_pool(family, r, w) for r in rows]
            for gamma, alpha in product(self.gammas, self.alphas):
                ll = log_loss([self._finish(p, gamma, alpha) for p in pooled], actuals, labels)
                if ll < best_ll - _TIE:
                    best, best_ll = (family, w, gamma, alpha), ll
        for name, value in zip(("family", "w", "gamma", "alpha"), best):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "validation_log_loss", best_ll)
        return self

    def predict(self, specialist_preds):
        if self.family is None:
            raise MetricError("aggregator is not fitted")
        vecs = [self._vec(p) for p in specialist_preds]
        if len(vecs) != _N:
            raise MetricError("need exactly 3 specialist predictions")
        return self._finish(_pool(self.family, vecs, self.w), self.gamma, self.alpha)

    def summary(self):
        return {"family": self.family, "w": list(self.w), "gamma": self.gamma,
                "alpha": self.alpha, "validation_log_loss": self.validation_log_loss,
                "base_rates": dict(zip(self.labels, self.base_rates)),
                "grids": {"family": list(self.families), "w": [list(w) for w in self.weights],
                          "gamma": list(self.gammas), "alpha": list(self.alphas)}}
