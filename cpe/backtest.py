"""Leakage-safe football backtest: fit on train only, evaluate on test in kickoff order."""
from types import MappingProxyType

from .football import RESULTS, EloModel, FootballError, FrequencyBaseline, result_of
from .metrics import evaluate


def run_backtest(split, models=None, n_bins=10):
    """Return {model name: MetricReport}. Models are fit on `split.train` only and are
    not updated with test results; validation fixtures are never used here."""
    split.validate()
    if not split.train or not split.test:
        raise FootballError("backtest needs non-empty train and test sets")
    if models is None:
        models = {"frequency": FrequencyBaseline(), "elo": EloModel()}
    test = sorted(split.test, key=lambda f: (f.kickoff, f.fixture_id))
    actuals = [result_of(f) for f in test]
    reports = {}
    for name, model in models.items():
        model.fit(split.train)
        reports[name] = evaluate([model.predict(f) for f in test], actuals, RESULTS, n_bins)
    return MappingProxyType(reports)
