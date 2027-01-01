"""CPE-03g exploratory qualification of the form + Elo logistic model (stdlib only)."""
from .canonical import to_jsonable
from .football import RESULTS, ChronologicalSplit, FootballError, FrequencyBaseline, result_of
from .form_model import FormLogisticModel
from .metrics import evaluate, log_loss
from .qualify import BASELINE, _metrics, _predict, calibration_pass, paired_bootstrap_brier_diff
from .tune import TemperatureCalibrator, _compare

L2_GRID = (0.01, 0.1, 1.0)
MODEL = "form_logistic"
NOTE = ("Exploratory and non-confirmatory: the EPL, Bundesliga and La Liga test splits were "
        "already scored in earlier CPE protocols, so nothing here is promoted. Promotion "
        "requires a fresh, unseen fourth-league holdout.")


def qualify_form_football(fixtures, validation_start, test_start, resamples=2000,
                          seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    best = None
    for l2 in L2_GRID:  # grid order breaks ties
        model = FormLogisticModel(l2=l2).fit(split.train)  # train only
        score = log_loss(_predict(model, split.validation), actuals["validation"], RESULTS)
        if best is None or score < best[1]:
            best = (model, score, l2)
    model, tuning_ll, l2 = best
    fitted = {BASELINE: FrequencyBaseline(smoothing=1.0).fit(split.train), MODEL: model}
    preds, models = {}, {BASELINE: {"parameters": {"smoothing": 1.0}},
                         MODEL: {"parameters": {"l2": l2, "max_iter": model.max_iter,
                                                "lr": model.lr},
                                 "tuning_validation_log_loss": tuning_ll}}
    for name, m in fitted.items():
        for part in ("validation", "test"):
            preds[name, part] = _predict(m, getattr(split, part))
    cal = TemperatureCalibrator().fit(preds[MODEL, "validation"], actuals["validation"],
                                      RESULTS)  # validation only
    models[MODEL + "_calibrated"] = {"parameters": {"base": MODEL, "gamma": cal.gamma}}
    for part in ("validation", "test"):
        preds[MODEL + "_calibrated", part] = [cal.calibrate(p) for p in preds[MODEL, part]]
    reports = {}
    for name in models:
        for part in ("validation", "test"):
            reports[name, part] = evaluate(preds[name, part], actuals[part], RESULTS)
            models[name][part] = _metrics(reports[name, part])
    comparisons = {}
    for name in (MODEL, MODEL + "_calibrated"):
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
        "selected": {"l2": l2, "gamma": cal.gamma, "validation_log_loss": tuning_ll,
                     "calibrated_validation_log_loss": cal.validation_log_loss},
        "calibrators": {MODEL: cal.summary()},
        "models": models,
        "comparisons": comparisons,
    })
