"""CPE-03g exploratory form + Elo logistic qualification: validation-only tuning + calibration."""
from .canonical import to_jsonable
from .football import RESULTS, ChronologicalSplit, FootballError, FrequencyBaseline, result_of
from .form_model import FormLogisticModel
from .metrics import evaluate, log_loss
from .qualify import BASELINE, _metrics, calibration_pass, paired_bootstrap_brier_diff
from .tune import TemperatureCalibrator, _compare

L2_GRID = (0.01, 0.1, 1.0)
MODEL = "form_logistic"
NOTE = ("Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in "
        "earlier CPE protocols, so nothing here is promoted. Promotion requires a fresh, unseen "
        "fourth-league holdout scored only after this protocol and model are frozen.")


def tune_form(train, validation, actuals):
    best = None
    for l2 in L2_GRID:  # grid order breaks ties
        params = {"l2": l2, "max_iter": 400, "lr": 0.5}
        model = FormLogisticModel(**params).fit(train)  # train only
        score = log_loss([model.predict(f) for f in validation], actuals, RESULTS)
        if best is None or score < best["score"]:
            best = {"model": model, "params": params, "score": score}
    return best


def qualify_form_football(fixtures, validation_start, test_start, resamples=2000, seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    baseline = FrequencyBaseline(smoothing=1).fit(split.train)
    tuned = tune_form(split.train, split.validation, actuals["validation"])
    fitted = {BASELINE: baseline, MODEL: tuned["model"]}
    preds = {(n, p): [m.predict(f) for f in getattr(split, p)]
             for n, m in fitted.items() for p in ("validation", "test")}
    cal = TemperatureCalibrator().fit(preds[MODEL, "validation"], actuals["validation"],
                                      RESULTS)  # validation only
    cal_name = MODEL + "_calibrated"
    for part in ("validation", "test"):
        preds[cal_name, part] = [cal.calibrate(p) for p in preds[MODEL, part]]
    models = {BASELINE: {"parameters": {"smoothing": 1.0}},
              MODEL: {"parameters": tuned["params"], "tuning_validation_log_loss": tuned["score"]},
              cal_name: {"parameters": {"base": MODEL, "gamma": cal.gamma}}}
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
        "selected": {"l2": tuned["params"]["l2"], "parameters": tuned["params"],
                     "validation_log_loss": tuned["score"], "gamma": cal.gamma},
        "calibrators": {MODEL: cal.summary()},
        "models": models,
        "comparisons": comparisons,
    })
