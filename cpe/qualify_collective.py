"""CPE-04 exploratory collective (Elo + Dixon-Coles + form) qualification (stdlib only)."""
from .canonical import to_jsonable
from .collective import CollectiveAggregator
from .football import RESULTS, ChronologicalSplit, FootballError, FrequencyBaseline, result_of
from .metrics import evaluate
from .qualify import BASELINE, _metrics, calibration_pass, paired_bootstrap_brier_diff
from .qualify_calibrated import _base_rates
from .qualify_dc import tune_dixon_coles
from .qualify_form import tune_form
from .tune import _compare, tune_elo

COLLECTIVE = "collective"
SPECIALISTS = ("elo", "dixon_coles", "form_logistic")
NOTE = ("Exploratory and non-confirmatory: the pinned leagues' test splits were already scored in "
        "earlier CPE stages, so nothing here is promoted. Promotion requires confirmation on a "
        "fresh, unseen fifth league not used in development; forecasts are advisory only.")


def qualify_collective_football(fixtures, validation_start, test_start, resamples=2000,
                                seed=20270101):
    split = ChronologicalSplit.from_fixtures(fixtures, validation_start, test_start)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    actuals = {part: [result_of(f) for f in getattr(split, part)]
               for part in ("validation", "test")}
    val = actuals["validation"]
    baseline = FrequencyBaseline(smoothing=1).fit(split.train)
    tuned = {"elo": tune_elo(split.train, split.validation, val),
             "dixon_coles": tune_dixon_coles(split.train, split.validation, val),
             "form_logistic": tune_form(split.train, split.validation, val)}
    fitted = {BASELINE: baseline, **{n: tuned[n]["model"] for n in SPECIALISTS}}
    preds = {(n, p): [m.predict(f) for f in getattr(split, p)]
             for n, m in fitted.items() for p in ("validation", "test")}
    agg = CollectiveAggregator().fit([preds[n, "validation"] for n in SPECIALISTS], val,
                                     RESULTS, _base_rates(split.train))  # validation only
    for part in ("validation", "test"):
        preds[COLLECTIVE, part] = [agg.predict(row) for row in
                                   zip(*(preds[n, part] for n in SPECIALISTS))]
    selected = {"family": agg.family, "w": list(agg.w), "gamma": agg.gamma, "alpha": agg.alpha,
                "validation_log_loss": agg.validation_log_loss}
    models = {BASELINE: {"parameters": {"smoothing": 1.0}}}
    for n in SPECIALISTS:
        models[n] = {"parameters": tuned[n]["params"],
                     "tuning_validation_log_loss": tuned[n]["score"]}
    models[COLLECTIVE] = {"parameters": {k: selected[k] for k in ("family", "w", "gamma", "alpha")}}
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
        "selected": {**selected, "specialists": {n: tuned[n]["params"] for n in SPECIALISTS}},
        "calibrators": {COLLECTIVE: agg.summary()},
        "models": models,
        "comparisons": comparisons,
    })
