"""CPE-03g exploratory qualification of the form + Elo logistic model (stdlib only)."""
from .canonical import to_jsonable
from .football import RESULTS, ChronologicalSplit, FootballError, FrequencyBaseline, result_of
from .form_model import FormLogisticModel
from .metrics import evaluate, log_loss
from .qualify import (BASELINE, _metrics, _predict, calibration_pass,
                      paired_bootstrap_brier_diff)
from .tune import TemperatureCalibrator, _compare

L2_GRID = (0.01, 0.1, 1.0)
MODEL = "form_logistic"
NOTE = ("Exploratory and non-confirmatory: the EPL, Bundesliga and La Liga test splits were already "
        "scored in earlier protocols, so nothing here is promoted. Promotion requires a fresh, "
        "unseen fourth-league holdout.")


def qualify_form_football(fixtures, validation_start, test_start, resamples=2000, seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    best, tuning = None, {}
    for l2 in L2_GRID:  # grid order breaks ties
        model = FormLogisticModel(l2=l2).fit(split.train)  # train only
        score = log_loss(_predict(model, split.validation), actuals["validation"], RESULTS)
        tuning[str(l2)] = score
        if best is None or score < best["score"]:
            best = {"model": model, "l2": l2, "score": score}
    model = best["model"]
    baseline = FrequencyBaseline(smoothing=1.0).fit(split.train)
    preds = {}
    for part in ("validation", "test"):
        preds[BASELINE, part] = _predict(baseline, getattr(split, part))
        preds[MODEL, part] = _predict(model, getattr(split, part))
    cal = TemperatureCalibrator().fit(preds[MODEL, "validation"], actuals["validation"],
                                      RESULTS)  # validation only
    cal_name = MODEL + "_calibrated"
    for part in ("validation", "test"):
        preds[cal_name, part] = [cal.calibrate(p) for p in preds[MODEL, part]]
    models = {
        BASELINE: {"parameters": {"smoothing": 1.0}},
        MODEL: {"parameters": {"l2": best["l2"], "max_iter": model.max_iter, "lr": model.lr},
                "tuning_validation_log_loss": best["score"]},
        cal_name: {"parameters": {"base": MODEL, "gamma": cal.gamma}},
    }
    reports = {}
    for name in models:
        for part in ("validation", "test"):
            reports[name, part] = evaluate(preds[name, part], actuals[part], RESULTS)
            models[name][part] = _metrics(reports[name, part])
    comparisons = {}
    for name in (MODEL, cal_name):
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
        "selected": {"parameters": models[MODEL]["parameters"],
                     "validation_log_loss": best["score"], "l2": best["l2"], "gamma": cal.gamma,
                     "l2_grid": list(L2_GRID), "tuning_validation_log_loss": tuning},
        "calibrators": {MODEL: cal.summary()},
        "models": models,
        "comparisons": comparisons,
    })
