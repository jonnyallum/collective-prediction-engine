"""CPE-03c validation-only tuning + temperature calibration, exploratory (stdlib only)."""
import math
from dataclasses import dataclass, field
from itertools import product

from .canonical import to_jsonable
from .football import (RESULTS, ChronologicalSplit, EloModel, FootballError,
                       FrequencyBaseline, result_of)
from .metrics import MetricError, evaluate, log_loss, validate_probabilities
from .poisson import PoissonModel
from .qualify import (BASELINE, _metrics, _predict, calibration_pass,
                      paired_bootstrap_brier_diff)

GAMMAS = tuple(round(0.50 + 0.05 * i, 2) for i in range(21))  # 0.50 .. 1.50 step 0.05
ELO_GRID = {"initial_rating": (1500.0,), "home_advantage": (50.0, 65.0, 80.0),
            "k_factor": (10.0, 20.0, 30.0, 40.0), "draw_base": (0.20, 0.24, 0.28, 0.32)}
POISSON_GRID = (0.5, 1.0, 2.0, 5.0, 10.0)
_TIE = 1e-12
NOTE = ("Exploratory and non-confirmatory: the EPL test split was already scored in CPE-03 and "
        "CPE-03b, so nothing here is promoted. Promotion requires a fresh, unseen holdout.")


def _normalized(probs, labels):
    vec = validate_probabilities(probs, labels)
    total = math.fsum(vec)
    return tuple(v / total for v in vec)


@dataclass(frozen=True)
class TemperatureCalibrator:
    """p_i -> p_i**gamma / sum_j p_j**gamma; gamma chosen on validation log loss only."""
    gammas: tuple = GAMMAS
    gamma: float = field(default=None, init=False)
    validation_log_loss: float = field(default=None, init=False)
    labels: tuple = field(default=None, init=False)

    def __post_init__(self):
        gammas = tuple(self.gammas)
        if not gammas or any(isinstance(g, bool) or not isinstance(g, (int, float))
                             or not math.isfinite(g) or g <= 0 for g in gammas):
            raise MetricError("gammas must be a non-empty grid of positive finite numbers")
        object.__setattr__(self, "gammas", tuple(sorted(set(float(g) for g in gammas))))

    def _apply(self, vec, gamma):
        powered = [p ** gamma for p in vec]
        total = math.fsum(powered)
        return {lab: p / total for lab, p in zip(self.labels, powered)}

    def fit(self, predictions, actuals, labels):
        """Select gamma on validation data; the smaller gamma wins ties. Fits once only."""
        if self.gamma is not None:
            raise MetricError("calibrator is already fitted; it is never refit")
        labels = tuple(labels)
        vecs = [_normalized(p, labels) for p in predictions]
        object.__setattr__(self, "labels", labels)
        best_gamma, best_ll = None, math.inf
        for gamma in self.gammas:
            ll = log_loss([self._apply(v, gamma) for v in vecs], actuals, labels)
            if ll < best_ll - _TIE:
                best_gamma, best_ll = gamma, ll
        object.__setattr__(self, "gamma", best_gamma)
        object.__setattr__(self, "validation_log_loss", best_ll)
        return self

    def calibrate(self, probs):
        if self.gamma is None:
            raise MetricError("calibrator is not fitted")
        return self._apply(_normalized(probs, self.labels), self.gamma)

    def summary(self):
        return {"gamma": self.gamma, "validation_log_loss": self.validation_log_loss,
                "gamma_grid": {"min": self.gammas[0], "max": self.gammas[-1],
                               "points": len(self.gammas)}}


def _tune(candidates, make, train, validation, actuals):
    best = None
    for params in candidates:  # grid order breaks ties
        model = make(params).fit(train)  # train only
        score = log_loss(_predict(model, validation), actuals, RESULTS)
        if best is None or score < best["score"]:
            best = {"model": model, "params": params, "score": score}
    return best


def tune_elo(train, validation, actuals):
    keys = tuple(ELO_GRID)
    candidates = [dict(zip(keys, vals)) for vals in product(*ELO_GRID.values())]
    return _tune(candidates, lambda p: EloModel(**p), train, validation, actuals)


def tune_poisson(train, validation, actuals):
    candidates = [{"smoothing": s, "max_iter": 200, "tol": 1e-9, "max_goals": 10}
                  for s in POISSON_GRID]
    return _tune(candidates, lambda p: PoissonModel(p["smoothing"], p["max_iter"], p["tol"]),
                 train, validation, actuals)


def _compare(base, chal, boot, cal_ok):
    lower_brier, lower_ll = chal.brier < base.brier, chal.log_loss < base.log_loss
    reasons = []
    if not lower_brier:
        reasons.append("test Brier not lower than frequency baseline")
    if not lower_ll:
        reasons.append("test log loss not lower than frequency baseline")
    if not boot.ci_lower > 0:
        reasons.append("Brier-difference 95% CI does not lie above zero")
    if not cal_ok:
        reasons.append("calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)")
    return {
        "baseline": BASELINE, "lower_brier": lower_brier, "lower_log_loss": lower_ll,
        "brier_difference_bootstrap": {
            "mean_difference": boot.mean_difference, "ci_lower": boot.ci_lower,
            "ci_upper": boot.ci_upper, "resamples": boot.resamples, "seed": boot.seed,
            "convention": "baseline minus challenger; positive = challenger better"},
        "calibration_pass": cal_ok,
        "exploratory_criteria_met": not reasons,
        "promoted": False,
        "reasons": reasons or ["all exploratory criteria met (not a confirmation)"],
    }


def qualify_tuned_football(fixtures, validation_start, test_start, resamples=2000,
                           seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    baseline = FrequencyBaseline(smoothing=1.0).fit(split.train)
    tuned = {"elo": tune_elo(split.train, split.validation, actuals["validation"]),
             "poisson": tune_poisson(split.train, split.validation, actuals["validation"])}
    fitted = {BASELINE: baseline, **{n: t["model"] for n, t in tuned.items()}}
    preds, models, calibrators = {}, {BASELINE: {"parameters": {"smoothing": 1.0}}}, {}
    for name, model in fitted.items():
        if name != BASELINE:
            models[name] = {"parameters": tuned[name]["params"],
                            "tuning_validation_log_loss": tuned[name]["score"]}
        for part in ("validation", "test"):
            preds[name, part] = _predict(model, getattr(split, part))
    for name in tuned:
        cal = TemperatureCalibrator().fit(preds[name, "validation"], actuals["validation"],
                                          RESULTS)  # validation only
        calibrators[name] = cal.summary()
        models[name + "_calibrated"] = {"parameters": {"base": name, "gamma": cal.gamma}}
        for part in ("validation", "test"):
            preds[name + "_calibrated", part] = [cal.calibrate(p) for p in preds[name, part]]
    reports = {}
    for name in models:
        for part in ("validation", "test"):
            reports[name, part] = evaluate(preds[name, part], actuals[part], RESULTS)
            models[name][part] = _metrics(reports[name, part])
    comparisons = {}
    for name in models:
        if name == BASELINE:
            continue
        boot = paired_bootstrap_brier_diff(preds[BASELINE, "test"], preds[name, "test"],
                                           actuals["test"], RESULTS, resamples, seed)
        comparisons[name] = _compare(reports[BASELINE, "test"], reports[name, "test"], boot,
                                     calibration_pass(reports[name, "test"]))
    return to_jsonable({
        "exploratory_reused_test": True,
        "note": NOTE,
        "splits": {"train": len(split.train), "validation": len(split.validation),
                   "test": len(split.test), "validation_start": validation_start,
                   "test_start": test_start},
        "selected": {n: {"parameters": t["params"], "validation_log_loss": t["score"],
                         "gamma": calibrators[n]["gamma"]} for n, t in tuned.items()},
        "calibrators": calibrators,
        "models": models,
        "comparisons": comparisons,
    })
