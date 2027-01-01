"""CPE-03 real-data qualification: paired bootstrap and football model comparison (stdlib only)."""
import math
import random
from dataclasses import dataclass

from .canonical import to_jsonable
from .football import (RESULTS, ChronologicalSplit, EloModel, FootballError,
                       FrequencyBaseline, result_of)
from .metrics import MetricError, evaluate, validate_probabilities
from .poisson import PoissonModel

ECE_LIMIT = 0.03
BIN_GAP_LIMIT = 0.10
MIN_BIN_N = 30
BASELINE = "frequency"
CHALLENGERS = ("elo", "poisson")


@dataclass(frozen=True)
class BootstrapResult:
    mean_difference: float  # baseline Brier minus challenger Brier; positive = challenger better
    ci_lower: float
    ci_upper: float
    resamples: int
    seed: int


def row_brier(probs, actual, labels):
    """Multiclass Brier score of one forecast: sum over labels of (p - outcome)^2."""
    labels = tuple(labels)
    if actual not in labels:
        raise MetricError(f"unknown actual label {actual!r}")
    vec = validate_probabilities(probs, labels)
    return math.fsum((p - (lab == actual)) ** 2 for lab, p in zip(labels, vec))


def _quantile(sorted_vals, q):
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def paired_bootstrap_brier_diff(pred_a, pred_b, actuals, labels, resamples=2000, seed=20270101):
    """Paired percentile bootstrap of mean(brier_a - brier_b) over rows; a is the baseline."""
    pred_a, pred_b, actuals = tuple(pred_a), tuple(pred_b), tuple(actuals)
    if not actuals or not (len(pred_a) == len(pred_b) == len(actuals)):
        raise MetricError("predictions and actuals must be non-empty and equal length")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise MetricError("resamples must be an int >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise MetricError("seed must be an int")
    diffs = [row_brier(a, y, labels) - row_brier(b, y, labels)
             for a, b, y in zip(pred_a, pred_b, actuals)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(math.fsum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return BootstrapResult(
        mean_difference=math.fsum(diffs) / n,
        ci_lower=_quantile(means, 0.025),
        ci_upper=_quantile(means, 0.975),
        resamples=resamples,
        seed=seed,
    )


def calibration_pass(report):
    """Test ECE <= 0.03 and no populated (n >= 30) bin with |accuracy - confidence| > 0.10."""
    return report.ece <= ECE_LIMIT and not any(
        b.n >= MIN_BIN_N and abs(b.accuracy - b.mean_confidence) > BIN_GAP_LIMIT
        for b in report.reliability)


def _predict(model, fixtures):
    if isinstance(model, PoissonModel):
        return [model.predict(f, max_goals=10) for f in fixtures]
    return [model.predict(f) for f in fixtures]


def _metrics(report):
    return {"n": report.n, "brier": report.brier, "log_loss": report.log_loss,
            "accuracy": report.accuracy, "ece": report.ece,
            "reliability": [{"lower": b.lower, "upper": b.upper, "n": b.n,
                             "mean_confidence": b.mean_confidence, "accuracy": b.accuracy}
                            for b in report.reliability]}


def qualify_football(fixtures, validation_start, test_start, resamples=2000, seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    specs = {
        BASELINE: (FrequencyBaseline(smoothing=1.0), {"smoothing": 1.0}),
        "elo": (EloModel(initial_rating=1500.0, home_advantage=65.0, k_factor=20.0, draw_base=0.28),
                {"initial_rating": 1500.0, "home_advantage": 65.0, "k_factor": 20.0,
                 "draw_base": 0.28}),
        "poisson": (PoissonModel(smoothing=1.0, max_iter=200, tol=1e-9),
                    {"smoothing": 1.0, "max_iter": 200, "tol": 1e-9, "max_goals": 10}),
    }
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    preds, models, reports = {}, {}, {}
    for name, (model, params) in specs.items():
        model.fit(split.train)  # train only; never refit or updated afterwards
        models[name] = {"parameters": params}
        for part in ("validation", "test"):
            preds[name, part] = _predict(model, getattr(split, part))
            reports[name, part] = evaluate(preds[name, part], actuals[part], RESULTS)
            models[name][part] = _metrics(reports[name, part])

    comparisons = {}
    for name in CHALLENGERS:
        base, chal = reports[BASELINE, "test"], reports[name, "test"]
        boot = paired_bootstrap_brier_diff(preds[BASELINE, "test"], preds[name, "test"],
                                           actuals["test"], RESULTS, resamples, seed)
        lower_brier, lower_ll = chal.brier < base.brier, chal.log_loss < base.log_loss
        ci_excludes_zero = boot.ci_lower > 0 or boot.ci_upper < 0
        cal = calibration_pass(chal)
        reasons = []
        if not lower_brier:
            reasons.append("test Brier not lower than frequency baseline")
        if not lower_ll:
            reasons.append("test log loss not lower than frequency baseline")
        if not boot.ci_lower > 0:
            reasons.append("Brier-difference 95% CI does not exclude zero in the challenger's favour"
                           if not ci_excludes_zero else "Brier-difference 95% CI is entirely negative")
        if not cal:
            reasons.append("calibration criterion failed (test ECE > 0.03 or a populated bin gap > 0.10)")
        accepted = lower_brier and lower_ll and boot.ci_lower > 0 and cal
        comparisons[name] = {
            "baseline": BASELINE,
            "lower_brier": lower_brier,
            "lower_log_loss": lower_ll,
            "brier_difference_bootstrap": {
                "mean_difference": boot.mean_difference, "ci_lower": boot.ci_lower,
                "ci_upper": boot.ci_upper, "resamples": boot.resamples, "seed": boot.seed,
                "convention": "baseline minus challenger; positive = challenger better"},
            "calibration_pass": cal,
            "accepted": accepted,
            "reasons": reasons or ["all acceptance criteria met"],
        }
    return to_jsonable({
        "splits": {"train": len(split.train), "validation": len(split.validation),
                   "test": len(split.test), "validation_start": validation_start,
                   "test_start": test_start},
        "models": models,
        "comparisons": comparisons,
    })
