"""Chronological football backtest: fit on train only, evaluate on test."""
from types import MappingProxyType

from .football import RESULTS, ChronologicalSplit, EloModel, FrequencyBaseline, result_of
from .metrics import evaluate


def run_backtest(train, val, test, val_start, test_start, models=None, n_bins=10):
    """Return a read-only {model name: MetricsReport} over the test fixtures.

    Raises SplitLeakageError if train is at/after val_start (or test_start), or
    validation is at/after test_start. Validation fixtures are validated but
    not used for fitting or scoring. Models are fit in place on train only and
    never updated while predicting test fixtures.
    """
    split = ChronologicalSplit(tuple(train), tuple(val), tuple(test), val_start, test_start)
    models = dict(models) if models is not None else {
        "frequency": FrequencyBaseline(), "elo": EloModel()}
    outcomes = [result_of(f) for f in split.test]
    reports = {}
    for name, model in models.items():
        model.fit(split.train)
        preds = [model.predict(f) for f in split.test]
        reports[name] = evaluate(preds, outcomes, RESULTS, n_bins)
    return MappingProxyType(reports)
