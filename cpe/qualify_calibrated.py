"""CPE-03b exploratory qualification: validation-only shrinkage calibration (stdlib only)."""
from .calibrate import ALPHAS, ShrinkageCalibrator
from .canonical import to_jsonable
from .football import (RESULTS, ChronologicalSplit, EloModel, FootballError,
                       FrequencyBaseline, result_of)
from .metrics import evaluate
from .poisson import PoissonModel
from .qualify import (BASELINE, _metrics, _predict, calibration_pass,
                      paired_bootstrap_brier_diff)

CALIBRATED = ("elo", "poisson")
NOTE = ("Exploratory and non-confirmatory: the EPL test split was already scored in CPE-03, so "
        "nothing here is promoted. Promotion requires a fresh, unseen holdout.")


def _base_rates(train):
    counts = dict.fromkeys(RESULTS, 0)
    for f in train:
        counts[result_of(f)] += 1
    return {r: counts[r] / len(train) for r in RESULTS}


def qualify_calibrated_football(fixtures, validation_start, test_start, resamples=2000,
                                seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    specs = {
        BASELINE: (FrequencyBaseline(smoothing=1.0), {"smoothing": 1.0}),
        "elo": (EloModel(1500.0, 65.0, 20.0, 0.28),
                {"initial_rating": 1500.0, "home_advantage": 65.0, "k_factor": 20.0,
                 "draw_base": 0.28}),
        "poisson": (PoissonModel(smoothing=1.0, max_iter=200, tol=1e-9),
                    {"smoothing": 1.0, "max_iter": 200, "tol": 1e-9, "max_goals": 10}),
    }
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    rates = _base_rates(split.train)
    preds, models, calibrators = {}, {}, {}
    for name, (model, params) in specs.items():
        model.fit(split.train)  # train only; never refit afterwards
        models[name] = {"parameters": params}
        for part in ("validation", "test"):
            preds[name, part] = _predict(model, getattr(split, part))
    for name in CALIBRATED:
        cal = ShrinkageCalibrator(rates, ALPHAS).fit(
            preds[name, "validation"], actuals["validation"], RESULTS)  # validation only
        calibrators[name] = cal.summary()
        models[name + "_calibrated"] = {"parameters": {"base": name, "alpha": cal.alpha}}
        for part in ("validation", "test"):
            preds[name + "_calibrated", part] = [cal.predict_probs(p) for p in preds[name, part]]
    reports = {}
    for name in models:
        for part in ("validation", "test"):
            reports[name, part] = evaluate(preds[name, part], actuals[part], RESULTS)
            models[name][part] = _metrics(reports[name, part])

    comparisons = {}
    for name in models:
        if name == BASELINE:
            continue
        base, chal = reports[BASELINE, "test"], reports[name, "test"]
        boot = paired_bootstrap_brier_diff(preds[BASELINE, "test"], preds[name, "test"],
                                           actuals["test"], RESULTS, resamples, seed)
        lower_brier, lower_ll = chal.brier < base.brier, chal.log_loss < base.log_loss
        cal_ok = calibration_pass(chal)
        reasons = []
        if not lower_brier:
            reasons.append("test Brier not lower than frequency baseline")
        if not lower_ll:
            reasons.append("test log loss not lower than frequency baseline")
        if not boot.ci_lower > 0:
            reasons.append("Brier-difference 95% CI does not lie above zero")
        if not cal_ok:
            reasons.append("calibration rule failed (ECE > 0.03 or a populated bin gap > 0.10)")
        met = lower_brier and lower_ll and boot.ci_lower > 0 and cal_ok
        comparisons[name] = {
            "baseline": BASELINE,
            "lower_brier": lower_brier,
            "lower_log_loss": lower_ll,
            "brier_difference_bootstrap": {
                "mean_difference": boot.mean_difference, "ci_lower": boot.ci_lower,
                "ci_upper": boot.ci_upper, "resamples": boot.resamples, "seed": boot.seed,
                "convention": "baseline minus challenger; positive = challenger better"},
            "calibration_pass": cal_ok,
            "exploratory_criteria_met": met,
            "promoted": False,
            "reasons": reasons or ["all exploratory criteria met (not a confirmation)"],
        }
    return to_jsonable({
        "exploratory_reused_test": True,
        "note": NOTE,
        "splits": {"train": len(split.train), "validation": len(split.validation),
                   "test": len(split.test), "validation_start": validation_start,
                   "test_start": test_start},
        "calibrators": calibrators,
        "models": models,
        "comparisons": comparisons,
    })
