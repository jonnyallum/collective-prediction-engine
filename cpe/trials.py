"""CPE-07 trial accounting and Deflated Sharpe Ratio (stdlib only)."""
import math
from dataclasses import dataclass, field, fields
from numbers import Real
from statistics import NormalDist, variance

from .canonical import digest as _digest

EULER_GAMMA = 0.5772156649015329


class TrialError(ValueError):
    pass


class TrialConflictError(TrialError):
    pass


def _check_str(name, value):
    if not isinstance(value, str) or not value:
        raise TrialError(f"{name} must be a non-empty string")


def _check_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise TrialError(f"{name} must be a finite real number")


def _check_count(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TrialError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class TrialRecord:
    trial_id: str
    family: str
    hypothesis: str
    params_digest: str
    sharpe: float
    n_observations: int
    skew: float = 0.0
    kurtosis: float = 3.0
    digest: str = field(init=False)

    def __post_init__(self):
        for name in ("trial_id", "family", "hypothesis", "params_digest"):
            _check_str(name, getattr(self, name))
        for name in ("sharpe", "skew", "kurtosis"):
            _check_real(name, getattr(self, name))
        _check_count("n_observations", self.n_observations, 2)
        body = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "digest"}
        object.__setattr__(self, "digest", _digest(body))


class TrialLedger:
    """Append-only registry of trials; every registered trial counts."""

    def __init__(self):
        self._by_id = {}
        self._order = []

    def register(self, record):
        if not isinstance(record, TrialRecord):
            raise TrialError("record must be a TrialRecord")
        existing = self._by_id.get(record.trial_id)
        if existing is not None:
            if existing.digest == record.digest:
                return existing
            raise TrialConflictError(f"trial_id {record.trial_id!r} already registered with a different record")
        self._by_id[record.trial_id] = record
        self._order.append(record)
        return record

    @property
    def trials(self):
        return tuple(self._order)

    def family_trials(self, family):
        return tuple(r for r in self._order if r.family == family)

    def count(self, family):
        return len(self.family_trials(family))

    def trial(self, trial_id):
        try:
            return self._by_id[trial_id]
        except (KeyError, TypeError):
            raise TrialError(f"unknown trial_id {trial_id!r}") from None


def _check_trials_and_variance(n_trials, trial_sharpe_variance):
    _check_count("n_trials", n_trials, 1)
    _check_real("trial_sharpe_variance", trial_sharpe_variance)
    if trial_sharpe_variance < 0:
        raise TrialError("trial_sharpe_variance must be >= 0")


def expected_max_sharpe(n_trials, trial_sharpe_variance=0.0):
    _check_trials_and_variance(n_trials, trial_sharpe_variance)
    if n_trials == 1 or trial_sharpe_variance == 0:
        return 0.0
    nd = NormalDist()
    return math.sqrt(trial_sharpe_variance) * (
        (1 - EULER_GAMMA) * nd.inv_cdf(1 - 1 / n_trials)
        + EULER_GAMMA * nd.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(sharpe, n_observations, n_trials, trial_sharpe_variance=0.0,
                          skew=0.0, kurtosis=3.0):
    _check_real("sharpe", sharpe)
    _check_count("n_observations", n_observations, 2)
    _check_real("skew", skew)
    _check_real("kurtosis", kurtosis)
    sr0 = expected_max_sharpe(n_trials, trial_sharpe_variance)
    denom = 1 - skew * sharpe + ((kurtosis - 1) / 4) * sharpe ** 2
    if not denom > 0:
        raise TrialError("DSR variance denominator must be strictly positive")
    z = (sharpe - sr0) * math.sqrt(n_observations - 1) / math.sqrt(denom)
    return NormalDist().cdf(z)


def family_dsr(ledger, family, trial_id):
    if not isinstance(ledger, TrialLedger):
        raise TrialError("ledger must be a TrialLedger")
    _check_str("family", family)
    _check_str("trial_id", trial_id)
    members = ledger.family_trials(family)
    if not members:
        raise TrialError(f"unknown family {family!r}")
    target = ledger.trial(trial_id)
    if target.family != family:
        raise TrialError(f"trial {trial_id!r} is not in family {family!r}")
    n = len(members)
    v = variance([r.sharpe for r in members]) if n > 1 else 0.0
    sr0 = expected_max_sharpe(n, v)
    dsr = deflated_sharpe_ratio(target.sharpe, target.n_observations, n, v,
                                target.skew, target.kurtosis)
    return {
        "trial_id": trial_id,
        "family": family,
        "n_trials": n,
        "trial_sharpe_variance": v,
        "expected_max_sharpe": sr0,
        "deflated_sharpe_ratio": dsr,
        "sharpe": target.sharpe,
        "n_observations": target.n_observations,
    }
