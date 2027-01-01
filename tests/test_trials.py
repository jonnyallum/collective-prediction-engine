import dataclasses
import math
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    TrialConflictError, TrialError, TrialLedger, TrialRecord, deflated_sharpe_ratio,
    expected_max_sharpe, family_dsr,
)

G = 0.5772156649015329


def rec(trial_id="t1", family="f", sharpe=0.1, n=250, **kw):
    return TrialRecord(trial_id, family, "hyp", "pd", sharpe, n, **kw)


def test_error_hierarchy():
    assert issubclass(TrialError, ValueError)
    assert issubclass(TrialConflictError, TrialError)


@pytest.mark.parametrize("kw", [
    {"trial_id": ""}, {"family": ""}, {"hypothesis": ""}, {"params_digest": ""},
    {"trial_id": 1}, {"sharpe": float("nan")}, {"sharpe": float("inf")},
    {"sharpe": True}, {"sharpe": "0.1"}, {"skew": float("nan")}, {"skew": True},
    {"kurtosis": float("inf")}, {"kurtosis": False},
    {"n_observations": 1}, {"n_observations": True}, {"n_observations": 10.0},
])
def test_record_validation(kw):
    args = dict(trial_id="t", family="f", hypothesis="h", params_digest="p",
                sharpe=0.1, n_observations=10)
    args.update(kw)
    with pytest.raises(TrialError):
        TrialRecord(**args)


def test_record_defaults_and_digest():
    r = rec()
    assert r.skew == 0.0 and r.kurtosis == 3.0
    assert len(r.digest) == 64
    assert r.digest == rec().digest
    assert r.digest != rec(sharpe=0.2).digest
    assert r.digest != rec(kurtosis=4.0).digest
    with pytest.raises(TypeError):
        TrialRecord("t", "f", "h", "p", 0.1, 10, 0.0, 3.0, "x")


def test_record_immutable():
    r = rec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.sharpe = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.digest = "x"


def test_ledger_idempotent_and_conflict():
    lg = TrialLedger()
    lg.register(rec())
    lg.register(rec())
    assert len(lg.trials) == 1
    with pytest.raises(TrialConflictError):
        lg.register(rec(sharpe=0.5))
    assert lg.trial("t1").sharpe == 0.1
    assert len(lg.trials) == 1
    with pytest.raises(TrialError):
        lg.register("nope")


def test_ledger_queries():
    lg = TrialLedger()
    lg.register(rec("a", "f1"))
    lg.register(rec("b", "f2"))
    lg.register(rec("c", "f1"))
    assert isinstance(lg.trials, tuple) and len(lg.trials) == 3
    assert [r.trial_id for r in lg.family_trials("f1")] == ["a", "c"]
    assert isinstance(lg.family_trials("zz"), tuple) and lg.family_trials("zz") == ()
    assert lg.count("f1") == 2 and lg.count("zz") == 0
    with pytest.raises(TrialError):
        lg.trial("missing")


def test_expected_max_sharpe_cases():
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(10, 0.0) == 0.0
    nd = NormalDist()
    want = math.sqrt(0.04) * ((1 - G) * nd.inv_cdf(1 - 1 / 10) + G * nd.inv_cdf(1 - 1 / (10 * math.e)))
    assert expected_max_sharpe(10, 0.04) == pytest.approx(want)
    assert expected_max_sharpe(10, 0.04) > 0
    assert expected_max_sharpe(100, 0.04) > expected_max_sharpe(10, 0.04)
    assert expected_max_sharpe(10, 0.09) > expected_max_sharpe(10, 0.04)


@pytest.mark.parametrize("n,v", [(0, 0.0), (-1, 0.0), (True, 0.0), (2.0, 0.0),
                                 (2, -0.1), (2, float("nan")), (2, float("inf")), (2, True)])
def test_expected_max_sharpe_invalid(n, v):
    with pytest.raises(TrialError):
        expected_max_sharpe(n, v)


def test_dsr_single_trial_is_psr():
    got = deflated_sharpe_ratio(0.1, 101, 1)
    assert got == pytest.approx(NormalDist().cdf(0.1 * 10 / math.sqrt(1 + 0.5 * 0.01)))


def test_dsr_declines_with_trials():
    vals = [deflated_sharpe_ratio(0.2, 250, n, 0.01) for n in (1, 2, 10, 100, 1000)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_dsr_sign_cases():
    assert deflated_sharpe_ratio(0.0, 100, 1) == pytest.approx(0.5)
    assert deflated_sharpe_ratio(0.2, 100, 1) > 0.5
    assert deflated_sharpe_ratio(-0.2, 100, 1) < 0.5
    assert deflated_sharpe_ratio(0.1, 100, 5, 0.01) < deflated_sharpe_ratio(0.1, 100, 1)
    assert deflated_sharpe_ratio(0.1, 1000, 1) > deflated_sharpe_ratio(0.1, 100, 1)
    assert deflated_sharpe_ratio(0.1, 100, 1, skew=-1.0) < deflated_sharpe_ratio(0.1, 100, 1, skew=1.0)


def test_dsr_denominator_error():
    with pytest.raises(TrialError):
        deflated_sharpe_ratio(2.0, 100, 1, skew=5.0, kurtosis=1.0)
    with pytest.raises(TrialError):
        deflated_sharpe_ratio(1.0, 100, 1, skew=2.0, kurtosis=1.0)


@pytest.mark.parametrize("kw", [
    {"sharpe": float("nan")}, {"sharpe": True}, {"n_observations": 1},
    {"n_observations": 5.0}, {"n_trials": 0}, {"trial_sharpe_variance": -1.0},
    {"skew": float("inf")}, {"kurtosis": float("nan")}, {"kurtosis": True},
])
def test_dsr_validation(kw):
    args = dict(sharpe=0.1, n_observations=10, n_trials=2, trial_sharpe_variance=0.01)
    args.update(kw)
    with pytest.raises(TrialError):
        deflated_sharpe_ratio(**args)


def test_family_dsr_uses_all_trials():
    lg = TrialLedger()
    sharpes = [0.05, 0.10, 0.30, -0.02]
    for i, s in enumerate(sharpes):
        lg.register(rec(f"t{i}", "f", s, 200, skew=-0.1, kurtosis=4.0))
    lg.register(rec("other", "g", 9.0))
    out = family_dsr(lg, "f", "t2")
    mean = sum(sharpes) / 4
    var = sum((s - mean) ** 2 for s in sharpes) / 3
    assert set(out) == {"trial_id", "family", "n_trials", "trial_sharpe_variance",
                        "expected_max_sharpe", "deflated_sharpe_ratio", "sharpe",
                        "n_observations"}
    assert out["n_trials"] == 4 and out["family"] == "f" and out["trial_id"] == "t2"
    assert out["trial_sharpe_variance"] == pytest.approx(var)
    assert out["expected_max_sharpe"] == pytest.approx(expected_max_sharpe(4, var))
    assert out["sharpe"] == 0.3 and out["n_observations"] == 200
    assert out["deflated_sharpe_ratio"] == pytest.approx(
        deflated_sharpe_ratio(0.3, 200, 4, var, -0.1, 4.0))


def test_family_dsr_single_trial():
    lg = TrialLedger()
    lg.register(rec())
    out = family_dsr(lg, "f", "t1")
    assert out["n_trials"] == 1
    assert out["trial_sharpe_variance"] == 0.0 and out["expected_max_sharpe"] == 0.0


def test_family_dsr_more_trials_lower():
    lg = TrialLedger()
    lg.register(rec("a", "f", 0.2))
    before = family_dsr(lg, "f", "a")["deflated_sharpe_ratio"]
    lg.register(rec("b", "f", 0.0))
    lg.register(rec("c", "f", -0.1))
    assert family_dsr(lg, "f", "a")["deflated_sharpe_ratio"] < before


def test_family_dsr_errors():
    lg = TrialLedger()
    lg.register(rec("a", "f"))
    lg.register(rec("b", "g"))
    with pytest.raises(TrialError):
        family_dsr(lg, "nope", "a")
    with pytest.raises(TrialError):
        family_dsr(lg, "f", "missing")
    with pytest.raises(TrialError):
        family_dsr(lg, "f", "b")
    with pytest.raises(TrialError):
        family_dsr(lg, "", "a")
    with pytest.raises(TrialError):
        family_dsr(lg, "f", 1)
    with pytest.raises(TrialError):
        family_dsr(object(), "f", "a")


def test_family_dsr_deterministic():
    def build(order):
        lg = TrialLedger()
        for i in order:
            lg.register(rec(f"t{i}", "f", 0.05 * i))
        return lg
    a = family_dsr(build([1, 2, 3]), "f", "t2")
    assert a == family_dsr(build([1, 2, 3]), "f", "t2")
    assert a["deflated_sharpe_ratio"] == pytest.approx(
        family_dsr(build([3, 1, 2]), "f", "t2")["deflated_sharpe_ratio"])
