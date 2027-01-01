"""CPE-03b exploratory calibrated qualification: validation-only shrinkage of Elo and Poisson."""
from .calibrate import DEFAULT_ALPHAS, ShrinkageCalibrator
from .canonical import to_jsonable
from .football import (RESULTS, ChronologicalSplit, EloModel, FootballError,
                       FrequencyBaseline, result_of)
from .metrics import evaluate
from .poisson import PoissonModel
from .qualify import (BASELINE, CHALLENGERS, _metrics, _predict, calibration_pass,
                      paired_bootstrap_brier_diff)

NOTE = ("Exploratory and non-confirmatory: the EPL test split was already scored in CPE-03. "
        "No model is promoted; promotion requires a fresh, untouched holdout.")


def qualify_calibrated_football(fixtures, validation_start, test_start, resamples=2000,
                                seed=20270101):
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
    train_results = [result_of(f) for f in split.train]
    base_rates = {r: train_results.count(r) / len(train_results) for r in RESULTS}

    preds, models, reports = {}, {}, {}

    def record(key, part, probs, entry):
        preds[key, part] = probs
        reports[key, part] = evaluate(probs, actuals[part], RESULTS)
        entry[part] = _metrics(reports[key, part])

    for name, (model, params) in specs.items():
        model.fit(split.train)  # train only; never refit or updated afterwards
        models[name] = {"parameters": params}
        for part in ("validation", "test"):
            record(name, part, _predict(model, getattr(split, part)), models[name])

    calibration = {}
    for name in CHALLENGERS:
        cal = ShrinkageCalibrator(base_rates, DEFAULT_ALPHAS)
        cal.fit(preds[name, "validation"], actuals["validation"], RESULTS)  # validation only
        key = f"{name}_calibrated"
        calibration[name] = {"alpha": cal.alpha, "validation_log_loss": cal.validation_log_loss,
                             "base_rates": cal.base_rates}
        models[key] = {"parameters": {"alpha": cal.alpha, "base": name}}
        for part in ("validation", "test"):
            record(key, part, [cal.predict_probs(p) for p in preds[name, part]], models[key])

    comparisons = {}
    for name in CHALLENGERS:
        key = f"{name}_calibrated"
        base, chal = reports[BASELINE, "test"], reports[key, "test"]
        boot = paired_bootstrap_brier_diff(preds[BASELINE, "test"], preds[key, "test"],
                                           actuals["test"], RESULTS, resamples, seed)
        lower_brier, lower_ll = chal.brier < base.brier, chal.log_loss < base.log_loss
        cal_ok = calibration_pass(chal)
        reasons = []
        if not lower_brier:
            reasons.append("test Brier not lower than frequency baseline")
        if not lower_ll:
            reasons.append("test log loss not lower than frequency baseline")
        if not boot.ci_lower > 0:
            reasons.append("Brier-difference 95% CI does not lie entirely in the challenger's favour")
        if not cal_ok:
            reasons.append("calibration criterion failed (test ECE > 0.03 or a populated bin gap > 0.10)")
        comparisons[key] = {
            "baseline": BASELINE,
            "lower_brier": lower_brier,
            "lower_log_loss": lower_ll,
            "brier_difference_bootstrap": {
                "mean_difference": boot.mean_difference, "ci_lower": boot.ci_lower,
                "ci_upper": boot.ci_upper, "resamples": boot.resamples, "seed": boot.seed,
                "convention": "baseline minus challenger; positive = challenger better"},
            "calibration_pass": cal_ok,
            "meets_criteria_exploratory": lower_brier and lower_ll and boot.ci_lower > 0 and cal_ok,
            "promoted": False,
            "reasons": reasons or ["all acceptance criteria met (exploratory only; not promoted)"],
        }
    return to_jsonable({
        "splits": {"train": len(split.train), "validation": len(split.validation),
                   "test": len(split.test), "validation_start": validation_start,
                   "test_start": test_start},
        "protocol": {"alpha_grid": {"min": DEFAULT_ALPHAS[0], "max": DEFAULT_ALPHAS[-1],
                                    "step": 0.01},
                     "selection": "validation log loss; ties -> smaller alpha",
                     "base_rates": base_rates, "base_rates_source": "train empirical 1X2"},
        "calibration": calibration,
        "models": models,
        "comparisons": comparisons,
        "exploratory_reused_test": True,
        "note": NOTE,
    })
