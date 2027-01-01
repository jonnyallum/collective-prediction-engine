import hashlib
import sys
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    AgentOutput, ConflictError, ContractError, DomainPack, FeatureSnapshot,
    ForecastSnapshot, Ledger, LeakageError, MissingError, OutcomeRecord,
    OutcomeStatus, PredictionRequest, TenantError, canonical_json, digest,
)

T = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
HR, DAY = timedelta(hours=1), timedelta(days=1)
OPT = ("yes", "no")
NAN, INF = float("nan"), float("inf")


def h(c):
    return c * 64


def mk(cls, base, **k):
    return cls(**{**base, **k})


PACK = dict(tenant_id="t1", pack_id="p", version=1, target_type="binary", options=OPT, horizon=7 * DAY)
REQ = dict(tenant_id="t1", request_id="r1", pack_id="p", pack_version=1, target_type="binary",
           options=OPT, horizon=7 * DAY, issued_at=T, observation_cutoff=T - HR)
FEAT = dict(tenant_id="t1", feature_id="x1", request_id="r1", name="poll", value={"a": [1, 2.5]},
            event_time=T - 3 * HR, available_at=T - 2 * HR)
AGENT = dict(tenant_id="t1", output_id="a1", request_id="r1", agent_id="ag",
             probabilities={"yes": 0.7, "no": 0.3}, issued_at=T, provenance_digest=h("d"))
FC = dict(tenant_id="t1", forecast_id="f1", request_id="r1", revision=1, pack_id="p", pack_version=1,
          target_type="binary", options=OPT, horizon=7 * DAY, issued_at=T, observation_cutoff=T - HR,
          baseline_digest=h("a"), model_digest=h("b"), data_digest=h("c"), provenance_digest=h("d"))
OUT = dict(tenant_id="t1", outcome_id="o1", request_id="r1", status="RESOLVED",
           resolved_option="yes", knowledge_time=T + DAY)


def pack(**k): return mk(DomainPack, PACK, **k)
def req(**k): return mk(PredictionRequest, REQ, **k)
def feat(**k): return mk(FeatureSnapshot, FEAT, **k)
def agent(**k): return mk(AgentOutput, AGENT, **k)
def out(**k): return mk(OutcomeRecord, OUT, **k)


def fc(probs=None, **k):
    k.setdefault("probabilities", {"yes": 0.6, "no": 0.4} if probs is None else probs)
    return mk(ForecastSnapshot, FC, **k)


def led():
    L = Ledger()
    L.add_pack(pack())
    L.add_request(req())
    return L


BAD = [
    lambda: pack(options=("yes",)), lambda: pack(options=("a", "a")), lambda: pack(options="yn"),
    lambda: pack(tenant_id=""), lambda: pack(tenant_id=None), lambda: pack(target_type=" "),
    lambda: pack(version=0), lambda: pack(version=True), lambda: pack(horizon=timedelta(0)),
    lambda: req(issued_at=T.replace(tzinfo=None)),
    lambda: req(issued_at=T.astimezone(timezone(timedelta(hours=2)))),
    lambda: req(observation_cutoff=T + HR), lambda: req(observation_cutoff=None),
    lambda: feat(event_time=T.replace(tzinfo=None)), lambda: feat(available_at=T - 4 * HR),
    lambda: feat(value=NAN), lambda: feat(value=object()), lambda: feat(name=""),
    lambda: agent(provenance_digest="xyz"), lambda: agent(provenance_digest=h("A")),
    lambda: agent(probabilities={"yes": 1.0}),
    lambda: fc(revision=0), lambda: fc(baseline_digest=""), lambda: fc(model_digest=h("g")),
    lambda: fc(data_digest=None), lambda: fc(provenance_digest=h("a")[:-1]),
    lambda: fc({"yes": 0.5, "maybe": 0.5}), lambda: fc(observation_cutoff=T + HR),
    lambda: fc(issued_at=T.replace(tzinfo=None)), lambda: fc(tenant_id=""),
    lambda: out(status="BOGUS"), lambda: out(resolved_option=None),
    lambda: out(status="CANCELLED"), lambda: out(status="UNRESOLVED", resolved_option="yes"),
    lambda: out(knowledge_time=T.replace(tzinfo=None)),
]


def test_valid_fixtures():
    recs = [pack(), req(), feat(), agent(), fc(), out()]
    assert all(len(r.digest) == 64 for r in recs)
    assert fc().options == OPT and out().status is OutcomeStatus.RESOLVED


@pytest.mark.parametrize("make", BAD)
def test_invalid_fixtures(make):
    with pytest.raises(ContractError):
        make()


def test_digest_stability():
    assert canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode("utf-8")
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})
    assert digest({"a": 1}) == hashlib.sha256(b'{"a":1}').hexdigest()
    assert pack().digest == pack().digest != pack(version=2).digest
    assert feat(value={"a": 1, "b": 2}).digest == feat(value={"b": 2, "a": 1}).digest
    assert fc().digest == fc({"no": 0.4, "yes": 0.6}).digest


@pytest.mark.parametrize("v", [NAN, INF, -INF])
def test_non_finite_rejected(v):
    with pytest.raises(ValueError):
        canonical_json({"x": [v]})
    with pytest.raises(ValueError):
        digest(v)


def test_immutable():
    f, src = fc(), {"yes": 0.6, "no": 0.4}
    with pytest.raises(FrozenInstanceError):
        f.revision = 2
    with pytest.raises(TypeError):
        f.probabilities["yes"] = 1.0
    with pytest.raises(TypeError):
        feat().value["a"] = 1
    g = fc(src)
    src["yes"] = 0.0
    assert g.probabilities["yes"] == 0.6


@pytest.mark.parametrize("p", [
    {}, {"yes": 1.0}, {"yes": 0.5, "no": 0.4}, {"yes": -0.1, "no": 1.1}, {"yes": NAN, "no": 1.0},
    {"yes": INF, "no": -INF}, {"yes": True, "no": 0.0}, {"yes": 0.6 + 2e-9, "no": 0.4},
    {"yes": "0.6", "no": 0.4}, {"yes": 0.5, "no": 0.3, "x": 0.2}, [0.5, 0.5],
])
def test_bad_probabilities(p):
    with pytest.raises(ContractError):
        fc(p)


def test_probabilities_none_and_tolerance():
    with pytest.raises(ContractError):
        fc(probabilities=None)
    assert fc({"yes": 0.6 + 5e-10, "no": 0.4}) and fc({"yes": 1, "no": 0}).probabilities["yes"] == 1.0


def test_feature_leakage():
    L = led()
    L.add_feature(feat(available_at=T - HR))
    for i, a in enumerate((T - HR + timedelta(seconds=1), T, T + HR)):
        with pytest.raises(LeakageError):
            L.add_feature(feat(feature_id=f"bad{i}", available_at=a))
        with pytest.raises(MissingError):
            L.get("feature", "t1", f"bad{i}")
    with pytest.raises(MissingError):
        L.add_feature(feat(feature_id="y", request_id="nope"))


def test_outcome_leakage():
    for kt in (T - HR, T):
        with pytest.raises(LeakageError):
            led().add_outcome(out(knowledge_time=kt))
    L = led()
    L.add_outcome(out())
    with pytest.raises(LeakageError):
        L.add_forecast(fc(issued_at=T + DAY))
    L = led()
    L.add_forecast(fc(issued_at=T + 2 * DAY))
    with pytest.raises(LeakageError):
        L.add_outcome(out())


def test_cross_tenant_refusal():
    L = led()
    L.add_feature(feat())
    for call in (
        lambda: L.add_feature(feat(tenant_id="t2", feature_id="x2")),
        lambda: L.add_feature(feat(tenant_id="t2")),
        lambda: L.add_request(req(tenant_id="t2")),
        lambda: L.add_request(req(tenant_id="t2", request_id="r2")),
        lambda: L.add_pack(pack(tenant_id="t2")),
        lambda: L.add_forecast(fc(tenant_id="t2")),
        lambda: L.add_outcome(out(tenant_id="t2")),
        lambda: L.get("request", "t2", "r1"),
        lambda: L.history("t2", "r1"),
    ):
        with pytest.raises(TenantError):
            call()
    assert L.history("t1", "r1") == ()


def test_idempotent_retry():
    L = led()
    for add, make in [(L.add_pack, pack), (L.add_request, req), (L.add_feature, feat),
                      (L.add_forecast, fc), (L.add_outcome, out)]:
        assert add(make()) is add(make())
    assert L.add_forecast(fc()).forecast_id == "f1" and len(L.history("t1", "r1")) == 1


def test_conflicting_duplicates():
    L = led()
    for add, a, b in [
        (L.add_pack, pack(), pack(horizon=DAY)),
        (L.add_request, req(), req(observation_cutoff=T - 2 * HR)),
        (L.add_feature, feat(), feat(value=2)),
        (L.add_forecast, fc(), fc({"yes": 0.5, "no": 0.5})),
        (L.add_outcome, out(), out(resolved_option="no")),
    ]:
        add(a)
        with pytest.raises(ConflictError):
            add(b)
    with pytest.raises(ConflictError):
        L.add_outcome(out(outcome_id="o2"))
    L.add_pack(pack(version=2, horizon=DAY))


def test_revisions_append_only():
    L = led()
    f1 = L.add_forecast(fc())
    for bad in (
        fc(forecast_id="f3", revision=3, issued_at=T + HR),
        fc(forecast_id="fx", revision=1),
        fc(forecast_id="f5", revision=2, observation_cutoff=T - 2 * HR),
        fc({"yes": 0.5, "maybe": 0.5}, forecast_id="f4", revision=2, options=("yes", "maybe")),
    ):
        with pytest.raises(ConflictError):
            L.add_forecast(bad)
    f2 = L.add_forecast(fc({"yes": 0.5, "no": 0.5}, forecast_id="f2", revision=2, issued_at=T + HR))
    hist = L.history("t1", "r1")
    assert [f.revision for f in hist] == [1, 2] and hist[0] is f1 and hist[1] is f2
    assert f1.probabilities["yes"] == 0.6


@pytest.mark.parametrize("status,opt", [
    ("RESOLVED", "yes"), ("LATE", "no"), ("UNRESOLVED", None), ("CANCELLED", None),
    (OutcomeStatus.RESOLVED, "yes"),
])
def test_outcome_statuses(status, opt):
    o = led().add_outcome(out(status=status, resolved_option=opt))
    assert o.status is OutcomeStatus(status)


def test_outcome_status_set_and_unknown_option():
    assert {s.value for s in OutcomeStatus} == {"RESOLVED", "UNRESOLVED", "CANCELLED", "LATE"}
    with pytest.raises(ContractError):
        led().add_outcome(out(resolved_option="maybe"))
