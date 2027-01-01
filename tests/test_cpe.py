import hashlib
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from cpe import (
    AgentOutput,
    ConflictError,
    ConsistencyError,
    ContractError,
    DomainPack,
    FeatureSnapshot,
    ForecastSnapshot,
    LeakageError,
    Ledger,
    OutcomeRecord,
    OutcomeStatus,
    PredictionRequest,
    TenantIsolationError,
    UnknownReferenceError,
    canonical_bytes,
    sha256_digest,
)

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
D = sha256_digest("fixture")
OPTS = ("no", "yes")


def pack(tenant="t1"):
    return DomainPack("p1", tenant, "1", "binary", OPTS, 3600, D)


def request(tenant="t1", rid="r1"):
    return PredictionRequest(rid, tenant, "p1", "binary", OPTS, 3600, T0, T0 - timedelta(minutes=5))


def feature(available_at=None, fid="f1", tenant="t1"):
    at = available_at or T0 - timedelta(minutes=10)
    return FeatureSnapshot(fid, tenant, "r1", "price", 1.5, at - timedelta(minutes=1), at)


def forecast(rev=1, fid="fc1", tenant="t1", probs=None, **kw):
    base = dict(
        forecast_id=fid, tenant_id=tenant, request_id="r1", revision=rev, version="v1",
        issued_at=T0, observation_cutoff=T0 - timedelta(minutes=5),
        probabilities=probs or {"yes": 0.7, "no": 0.3},
        baseline_digest=D, model_digest=D, data_digest=D, provenance_digest=D,
    )
    base.update(kw)
    return ForecastSnapshot(**base)


def outcome(status="RESOLVED", oid="o1", winner="yes", tenant="t1", known_at=None):
    return OutcomeRecord(oid, tenant, "r1", status, known_at or T0 + timedelta(hours=2), winner)


@pytest.fixture
def ledger():
    led = Ledger()
    led.add_pack(pack())
    led.add_request(request())
    return led


def test_canonical_bytes_and_digest_stable():
    a = canonical_bytes({"b": [1, 2], "a": "é"})
    assert a == '{"a":"é","b":[1,2]}'.encode("utf-8")
    assert canonical_bytes({"a": "é", "b": [1, 2]}) == a
    assert sha256_digest({"b": [1, 2], "a": "é"}) == hashlib.sha256(a).hexdigest()
    assert request().digest() == request().digest()
    assert request().digest() != request(rid="r2").digest()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_canonical_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        canonical_bytes({"x": bad})


def test_canonical_rejects_naive_datetime():
    with pytest.raises(ValueError):
        canonical_bytes(datetime(2026, 1, 1))


def test_valid_fixtures_and_immutability():
    assert forecast().probabilities == (("no", 0.3), ("yes", 0.7))
    with pytest.raises(FrozenInstanceError):
        forecast().revision = 2
    with pytest.raises(FrozenInstanceError):
        request().tenant_id = "other"


def test_invalid_request_fixtures():
    r = request()
    with pytest.raises(ContractError):
        replace(r, issued_at=datetime(2026, 1, 1, 12, 0))
    with pytest.raises(ContractError):
        replace(r, issued_at=T0.astimezone(timezone(timedelta(hours=2))))
    with pytest.raises(ContractError):
        replace(r, observation_cutoff=T0 + timedelta(seconds=1))
    with pytest.raises(ContractError):
        replace(r, tenant_id="")
    with pytest.raises(ContractError):
        replace(r, target_type=" ")
    with pytest.raises(ContractError):
        replace(r, allowed_options=("yes",))
    with pytest.raises(ContractError):
        replace(r, allowed_options=("yes", "yes"))
    with pytest.raises(ContractError):
        replace(r, horizon_seconds=0)


def test_invalid_feature_and_digests():
    f = feature()
    with pytest.raises(ContractError):
        replace(f, event_time=f.available_at + timedelta(seconds=1))
    with pytest.raises(ContractError):
        replace(f, available_at=datetime(2026, 1, 1))
    with pytest.raises(ContractError):
        replace(f, value=float("nan"))
    with pytest.raises(ContractError):
        replace(f, value=[1])
    with pytest.raises(ContractError):
        forecast(data_digest="abc")
    with pytest.raises(ContractError):
        forecast(model_digest=D.upper())
    with pytest.raises(ContractError):
        forecast(rev=0)


@pytest.mark.parametrize(
    "probs",
    [
        {"yes": 0.6, "no": 0.3},
        {"yes": 1.2, "no": -0.2},
        {"yes": float("nan"), "no": 0.5},
        {"yes": float("inf"), "no": 0.0},
        {"yes": True, "no": 0},
        {"yes": 1.0},
        {},
    ],
)
def test_probability_validation(probs):
    with pytest.raises(ContractError):
        forecast(probs=probs)
    with pytest.raises(ContractError):
        AgentOutput("a1", "t1", "r1", "agent", T0, probs, D, D)


def test_point_in_time_leakage(ledger):
    ledger.add_feature(feature(available_at=T0 - timedelta(minutes=5)))
    with pytest.raises(LeakageError):
        ledger.add_feature(feature(available_at=T0 - timedelta(minutes=4), fid="f2"))
    with pytest.raises(LeakageError):
        ledger.add_feature(feature(available_at=T0 + timedelta(hours=1), fid="f3"))


def test_forecast_rejects_leaky_references(ledger):
    ledger.add_feature(feature())
    ledger.add_forecast(forecast(feature_ids=("f1",)))
    ledger.add_outcome(outcome())
    with pytest.raises(LeakageError):
        ledger.add_forecast(forecast(rev=2, fid="fc2", prior_outcome_ids=("o1",)))
    with pytest.raises(UnknownReferenceError):
        ledger.add_forecast(forecast(rev=2, fid="fc2", feature_ids=("missing",)))


def test_cross_tenant_refusal(ledger):
    ledger.add_feature(feature())
    with pytest.raises(TenantIsolationError):
        ledger.add_request(request(tenant="t2"))
    with pytest.raises(TenantIsolationError):
        ledger.add_forecast(forecast(tenant="t2"))
    with pytest.raises(TenantIsolationError):
        ledger.add_pack(pack(tenant="t2"))
    with pytest.raises(TenantIsolationError):
        ledger.get_request("t2", "r1")
    with pytest.raises(TenantIsolationError):
        ledger.add_feature(feature(tenant="t2"))
    ledger.add_forecast(forecast())
    with pytest.raises(TenantIsolationError):
        ledger.get_forecast("t2", "fc1")


def test_retry_idempotency_and_conflict(ledger):
    first = ledger.add_forecast(forecast())
    assert ledger.add_forecast(forecast()) is first
    assert len(ledger.forecasts_for("t1", "r1")) == 1
    with pytest.raises(ConflictError):
        ledger.add_forecast(forecast(probs={"yes": 0.6, "no": 0.4}))
    with pytest.raises(ConflictError):
        ledger.add_forecast(forecast(fid="fc-other"))
    assert ledger.add_request(request()) is ledger.get_request("t1", "r1")
    with pytest.raises(ConflictError):
        ledger.add_request(replace(request(), horizon_seconds=3600, issued_at=T0 + timedelta(1)))


def test_immutable_revisions(ledger):
    fc1 = ledger.add_forecast(forecast())
    fc2 = ledger.add_forecast(forecast(rev=2, fid="fc2", version="v2", probs={"yes": 0.8, "no": 0.2}))
    assert ledger.forecasts_for("t1", "r1") == (fc1, fc2)
    assert ledger.get_forecast("t1", "fc1").probabilities == (("no", 0.3), ("yes", 0.7))
    with pytest.raises(ConsistencyError):
        ledger.add_forecast(forecast(rev=4, fid="fc4"))
    with pytest.raises(ConsistencyError):
        ledger.add_forecast(forecast(rev=3, fid="fc3", probs={"yes": 0.5, "maybe": 0.5}))
    with pytest.raises(ConsistencyError):
        ledger.add_forecast(forecast(rev=3, fid="fc3", observation_cutoff=T0 - timedelta(minutes=6)))


@pytest.mark.parametrize(
    "status,winner,valid",
    [
        ("RESOLVED", "yes", True),
        ("LATE", "no", True),
        ("UNRESOLVED", None, True),
        ("CANCELLED", None, True),
        ("RESOLVED", None, False),
        ("LATE", None, False),
        ("UNRESOLVED", "yes", False),
        ("CANCELLED", "yes", False),
        ("BOGUS", None, False),
    ],
)
def test_outcome_statuses(status, winner, valid):
    if valid:
        assert outcome(status, winner=winner).status is OutcomeStatus(status)
    else:
        with pytest.raises(ContractError):
            outcome(status, winner=winner)


def test_outcome_conflicts(ledger):
    first = ledger.add_outcome(outcome())
    assert ledger.add_outcome(outcome()) is first
    with pytest.raises(ConflictError):
        ledger.add_outcome(outcome(status="CANCELLED", winner=None))
    with pytest.raises(ConflictError):
        ledger.add_outcome(outcome(oid="o2", winner="no"))
    with pytest.raises(TenantIsolationError):
        ledger.add_outcome(outcome(tenant="t2"))


def test_outcome_winner_must_be_allowed(ledger):
    with pytest.raises(ConsistencyError):
        ledger.add_outcome(outcome(winner="maybe"))
