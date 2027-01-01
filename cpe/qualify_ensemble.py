"""CPE-03h exploratory Elo + Dixon-Coles ensemble qualification (stdlib only)."""
from .canonical import to_jsonable
from .ensemble import EnsembleCalibrator
from .football import RESULTS, ChronologicalSplit, FootballError, FrequencyBaseline, result_of
from .metrics import evaluate
from .qualify import BASELINE, _metrics, calibration_pass, paired_bootstrap_brier_diff
from .qualify_calibrated import _base_rates
from .qualify_dc import tune_dixon_coles
from .tune import _compare, tune_elo

ENSEMBLE = "ensemble"
NOTE = ("Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in "
        "earlier CPE stages, so nothing here is promoted. Promotion requires the frozen fresh "
        "Serie A holdout scored with this unchanged pipeline.")


def qualify_ensemble_football(fixtures, validation_start, test_start, resamples=2000,
                              seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    baseline = FrequencyBaseline(smoothing=1.0).fit(split.train)
    elo = tune_elo(split.train, split.validation, actuals["validation"])
    dc = tune_dixon_coles(split.train, split.validation, actuals["validation"])
    fitted = {BASELINE: baseline, "elo": elo["model"], "dixon_coles": dc["model"]}
    preds = {(n, p): [m.predict(f) for f in getattr(split, p)]
             for n, m in fitted.items() for p in ("validation", "test")}
    rates = _base_rates(split.train)
    cal = EnsembleCalibrator().fit(preds["elo", "validation"], preds["dixon_coles", "validation"],
                                   actuals["validation"], RESULTS, rates)  # validation only
    for part in ("validation", "test"):
        preds[ENSEMBLE, part] = [cal.predict(e, d) for e, d in
                                 zip(preds["elo", part], preds["dixon_coles", part])]
    models = {BASELINE: {"parameters": {"smoothing": 1.0}},
              "elo": {"parameters": elo["params"], "tuning_validation_log_loss": elo["score"]},
              "dixon_coles": {"parameters": dc["params"],
                              "tuning_validation_log_loss": dc["score"]},
              ENSEMBLE: {"parameters": {"w": cal.w, "gamma": cal.gamma, "alpha": cal.alpha}}}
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
        "selected": {"elo": elo["params"], "dixon_coles": dc["params"], "w": cal.w,
                     "gamma": cal.gamma, "alpha": cal.alpha,
                     "validation_log_loss": cal.validation_log_loss},
        "calibrators": {ENSEMBLE: cal.summary()},
        "models": models,
        "comparisons": comparisons,
    })
