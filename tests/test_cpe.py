import dataclasses
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cpe import (  # noqa: E402
    AgentOutput, ConflictError, ContractError, DomainPack, FeatureSnapshot,
    ForecastSnapshot, LeakageError, Ledger, LedgerError, OutcomeRecord,
    PredictionRequest, Status, TenantError, canonical_bytes, digest,
)

U = timezone.utc
T = datetime(2027, 1, 1, 12, tzinfo=U)
H = timedelta(hours=1)
OPT = ("yes", "no")


def h(c):
    return c * 64


def mk(cls, base, kw):
    return cls(**{**base, **kw})


def pack(**k):
    return mk(DomainPack, dict(tenant_id="t1", pack_id="p", version=1, target_type="binary",
                               options=OPT, horizon=timedelta(days=7)), k)


def req(**k):
    return mk(PredictionRequest, dict(tenant_id="t1", request_id="r1", pack_id="p", pack_version=1,
                                      target_type="binary", options=OPT, horizon=timedelta(days=7),
                                      issued_at=T, observation_cutoff=T - H), k)


def feat(**k):
    return mk(FeatureSnapshot, dict(tenant_id="t1", feature_id="f1", request_id="r1", name="x",
                                    value=1.5, event_time=T - 2 * H, available_at=T - 2 * H), k)


def agent(probs=None, **k):
    probs = {"yes": 0.7, "no": 0.3} if probs is None else probs
    return mk(AgentOutput, dict(tenant_id="t1", output_id="a1", request_id="r1", agent_id="g",
                                probabilities=probs, provenance_digest=h("d")), k)


def fc(probs=None, **k):
    probs = {"yes": 0.6, "no": 0.4} if probs is None else probs
    return mk(ForecastSnapshot, dict(
        tenant_id="t1", forecast_id="fc1", request_id="r1", revision=1, issued_at=T,
        observation_cutoff=T - H, probabilities=probs, baseline_digest=h("a"),
        model_digest=h("b"), data_digest=h("c"), provenance_digest=h("d")), k)


def out(**k):
    return mk(OutcomeRecord, dict(tenant_id="t1", outcome_id="o1", forecast_id="fc1",
                                  status="RESOLVED", known_at=T + H, option="yes"), k)


def led(forecast=True):
    L = Ledger()
    L.add_request(req())
    if forecast:
        L.add_forecast(fc())
    return L


def test_valid_fixtures():
    for o in (pack(), req(), feat(), agent(), fc(), out()):
        assert len(o.digest()) == 64
    assert fc().options == ("no", "yes")
    assert out().status is Status.RESOLVED


def test_canonical_and_digest_stability():
    assert canonical_bytes({"b": [1, 2], "a": "é"}) == '{"a":"é","b":[1,2]}'.encode()
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    assert digest({}) == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            canonical_bytes({"x": bad})
    assert fc().digest() == fc({"no": 0.4, "yes": 0.6}).digest()
    assert fc().digest() != fc({"yes": 0.5, "no": 0.5}).digest()


@pytest.mark.parametrize("build", [
    lambda: req(issued_at=datetime(2027, 1, 1)),
    lambda: req(observation_cutoff=datetime(2027, 1, 1)),
    lambda: req(issued_at=T.astimezone(timezone(timedelta(hours=2)))),
    lambda: feat(event_time=datetime(2027, 1, 1)),
    lambda: feat(available_at=datetime(2027, 1, 1)),
    lambda: fc(issued_at=datetime(2027, 1, 1)),
    lambda: out(known_at=datetime(2027, 1, 2)),
    lambda: pack(tenant_id=""),
    lambda: req(tenant_id=None),
    lambda: pack(target_type=" "),
    lambda: pack(options=("yes",)),
    lambda: pack(options=("yes", "yes")),
    lambda: pack(options="yesno"),
    lambda: pack(horizon=timedelta(0)),
    lambda: pack(horizon=7),
    lambda: pack(version=0),
    lambda: req(observation_cutoff=T + H),
    lambda: feat(event_time=T, available_at=T - H),
    lambda: feat(value=float("nan")),
    lambda: feat(value=[1]),
    lambda: fc(baseline_digest="abc"),
    lambda: fc(model_digest=h("G")),
    lambda: fc(data_digest=h("A")),
    lambda: agent(provenance_digest=None),
    lambda: fc(revision=0),
    lambda: fc(revision=True),
    lambda: out(status="DONE"),
    lambda: out(option=None),
    lambda: out(status="CANCELLED"),
    lambda: out(status="UNRESOLVED"),
])
def test_invalid_contracts(build):
    with pytest.raises(ContractError):
        build()


@pytest.mark.parametrize("probs", [
    {}, {"yes": 1.0}, {"yes": 0.6, "no": 0.5}, {"yes": 0.5, "no": 0.5 + 1e-8},
    {"yes": float("nan"), "no": 0.5}, {"yes": float("inf"), "no": 0.0},
    {"yes": -0.1, "no": 1.1}, {"yes": True, "no": 0.0}, {"yes": "0.5", "no": 0.5},
    {"": 0.5, "no": 0.5}, [("yes", 0.5), ("no", 0.5)],
])
@pytest.mark.parametrize("make", [fc, agent])
def test_invalid_probabilities(make, probs):
    with pytest.raises(ContractError):
        make(probs)


@pytest.mark.parametrize("probs", [
    {"yes": 0.5, "no": 0.5}, {"yes": 1, "no": 0}, {"yes": 0.5 + 1e-10, "no": 0.5},
    {"a": 0.2, "b": 0.3, "c": 0.5},
])
def test_valid_probabilities(probs):
    assert len(fc(probs).probabilities) == len(probs)


def test_immutability():
    f = fc()
    for name, val in (("revision", 2), ("probabilities", ()), ("tenant_id", "t2")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(f, name, val)
    assert isinstance(pack().options, tuple) and isinstance(f.probabilities, tuple)
    src = {"yes": 0.6, "no": 0.4}
    g = fc(src)
    src["yes"] = 0.0
    assert dict(g.probabilities) == {"yes": 0.6, "no": 0.4}


def test_leakage():
    L = led(False)
    L.add_feature(feat(feature_id="ok", available_at=T - H))
    for at in (T - H + timedelta(seconds=1), T, T + H):
        with pytest.raises(LeakageError):
            L.add_feature(feat(feature_id="late", event_time=T - 2 * H, available_at=at))
    with pytest.raises(LeakageError):
        L.add_forecast(fc(observation_cutoff=T))
    L = led()
    for at in (T - H, T, T - timedelta(days=1)):
        with pytest.raises(LeakageError):
            L.add_outcome(out(known_at=at))


def test_cross_tenant_refusal():
    L = led()
    L.add_feature(feat())
    for call in (
        lambda: L.add_feature(feat(tenant_id="t2", feature_id="f2")),
        lambda: L.add_output(agent(tenant_id="t2")),
        lambda: L.add_forecast(fc(tenant_id="t2")),
        lambda: L.add_outcome(out(tenant_id="t2")),
        lambda: L.add_request(req(tenant_id="t2")),
        lambda: L.add_feature(feat(tenant_id="t2")),
        lambda: L.get("request", "t2", "r1"),
        lambda: L.revisions("t2", "fc1"),
    ):
        with pytest.raises(TenantError):
            call()
    L.add_request(req(tenant_id="t2", request_id="r2"))
    L.add_forecast(fc(tenant_id="t2", forecast_id="fc2", request_id="r2"))
    assert L.get("forecast", "t1", ("fc1", 1)).tenant_id == "t1"


def test_idempotent_retry():
    L = led()
    a = L.add_feature(feat())
    assert L.add_feature(feat()) is a
    assert L.add_request(req()) is L.get("request", "t1", "r1")
    assert L.add_output(agent()) is L.add_output(agent())
    assert L.add_forecast(fc()) is L.get("forecast", "t1", ("fc1", 1))
    assert L.add_outcome(out()) is L.add_outcome(out())
    assert len(L.revisions("t1", "fc1")) == 1


def test_conflicts():
    L = led()
    L.add_feature(feat())
    L.add_output(agent())
    L.add_outcome(out())
    for call in (
        lambda: L.add_request(req(horizon=timedelta(days=1))),
        lambda: L.add_feature(feat(value=9.9)),
        lambda: L.add_output(agent({"yes": 0.5, "no": 0.5})),
        lambda: L.add_forecast(fc({"yes": 0.5, "no": 0.5})),
        lambda: L.add_outcome(out(status="LATE")),
        lambda: L.add_outcome(out(outcome_id="o2")),
    ):
        with pytest.raises(ConflictError):
            call()
    with pytest.raises(LedgerError):
        led().add_outcome(out(option="maybe"))


def test_revisions_append_only():
    L = led()
    with pytest.raises(ConflictError):
        L.add_forecast(fc(revision=3))
    r2 = L.add_forecast(fc({"yes": 0.55, "no": 0.45}, revision=2))
    assert [f.revision for f in L.revisions("t1", "fc1")] == [1, 2]
    assert L.get("forecast", "t1", ("fc1", 1)).probabilities == (("no", 0.4), ("yes", 0.6))
    assert L.add_forecast(fc()) is L.get("forecast", "t1", ("fc1", 1))
    assert L.add_forecast(fc({"yes": 0.55, "no": 0.45}, revision=2)) is r2
    L.add_request(req(request_id="r2"))
    with pytest.raises(ConflictError):
        L.add_forecast(fc(request_id="r2", revision=3))
    with pytest.raises(LedgerError):
        Ledger().add_forecast(fc())


@pytest.mark.parametrize("status,option", [
    ("RESOLVED", "no"), ("LATE", "yes"), ("UNRESOLVED", None), ("CANCELLED", None),
    (Status.RESOLVED, "yes"),
])
def test_outcome_statuses(status, option):
    o = led().add_outcome(out(status=status, option=option))
    assert o.status is Status(status) and o.option == option
    assert {s.value for s in Status} == {"RESOLVED", "UNRESOLVED", "CANCELLED", "LATE"}
