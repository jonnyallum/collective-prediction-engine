import hashlib
import math
import sys
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpe import (  # noqa: E402
    AgentOutput,
    ConflictError,
    ContractError,
    DomainPack,
    FeatureSnapshot,
    ForecastSnapshot,
    LeakageError,
    Ledger,
    MismatchError,
    OutcomeRecord,
    OutcomeStatus,
    PredictionRequest,
    UnknownReferenceError,
    canonical_bytes,
    sha256_hex,
)

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CUTOFF = T0 - timedelta(hours=1)
NAIVE = datetime(2026, 1, 1, 12, 0)
PLUS2 = datetime(2026, 1, 1, 14, 0, tzinfo=timezone(timedelta(hours=2)))
OPTS = ("yes", "no")


def d(ch):
    return ch * 64


def pack_kwargs(**over):
    kw = dict(tenant_id="t1", pack_id="pack-1", version="v1", target_type="binary_event",
              options=OPTS, horizon_seconds=86400)
    kw.update(over)
    return kw


def request_kwargs(**over):
    kw = dict(tenant_id="t1", request_id="req-1", pack_id="pack-1", pack_version="v1",
              target_type="binary_event", options=OPTS, horizon_seconds=86400,
              issued_at=T0, observation_cutoff=CUTOFF)
    kw.update(over)
    return kw


def feature_kwargs(**over):
    kw = dict(tenant_id="t1", feature_id="f-1", request_id="req-1", name="poll_margin",
              value=0.12, event_time=CUTOFF - timedelta(hours=2), available_at=CUTOFF)
    kw.update(over)
    return kw


def agent_kwargs(probs=None, **over):
    if probs is None:
        probs = {"yes": 0.6, "no": 0.4}
    kw = dict(tenant_id="t1", output_id="a-1", request_id="req-1", agent_id="agent-1",
              probabilities=probs, model_digest=d("a"), created_at=CUTOFF)
    kw.update(over)
    return kw


def forecast_kwargs(probs=None, **over):
    if probs is None:
        probs = {"yes": 0.6, "no": 0.4}
    kw = dict(tenant_id="t1", forecast_id="fc-1", request_id="req-1", revision=1,
              target_type="binary_event", options=OPTS, horizon_seconds=86400,
              issued_at=T0, observation_cutoff=CUTOFF, probabilities=probs,
              baseline_digest=d("b"), model_digest=d("c"), data_digest=d("d"),
              provenance_digest=d("e"))
    kw.update(over)
    return kw


def outcome_kwargs(**over):
    kw = dict(tenant_id="t1", outcome_id="o-1", forecast_id="fc-1", status="RESOLVED",
              resolved_option="yes", observed_at=T0 + timedelta(hours=23),
              known_at=T0 + timedelta(days=1))
    kw.update(over)
    return kw


def make_pack(**o): return DomainPack(**pack_kwargs(**o))
def make_request(**o): return PredictionRequest(**request_kwargs(**o))
def make_feature(**o): return FeatureSnapshot(**feature_kwargs(**o))
def make_agent(probs=None, **o): return AgentOutput(**agent_kwargs(probs, **o))
def make_forecast(probs=None, **o): return ForecastSnapshot(**forecast_kwargs(probs, **o))
def make_outcome(**o): return OutcomeRecord(**outcome_kwargs(**o))


def seeded(tenant="t1", ledger=None):
    ledger = Ledger() if ledger is None else ledger
    ledger.put_pack(make_pack(tenant_id=tenant))
    ledger.put_request(make_request(tenant_id=tenant))
    return ledger


def ready(tenant="t1"):
    ledger = seeded(tenant)
    ledger.put_forecast(make_forecast(tenant_id=tenant))
    return ledger


# ---- valid fixtures -------------------------------------------------------

def test_valid_fixtures_construct():
    assert make_pack().version == "v1"
    assert make_request().observation_cutoff == CUTOFF
    assert make_feature().value == 0.12
    assert dict(make_agent().probabilities) == {"no": 0.4, "yes": 0.6}
    assert make_forecast().revision == 1
    assert make_outcome().status is OutcomeStatus.RESOLVED


def test_utc_offset_zero_is_normalised():
    zero = timezone(timedelta(0), "custom")
    assert make_request(issued_at=T0.astimezone(zero)).issued_at.tzinfo is timezone.utc


# ---- invalid fixtures -----------------------------------------------------

INVALID = [
    (DomainPack, pack_kwargs, {"tenant_id": ""}),
    (DomainPack, pack_kwargs, {"tenant_id": None}),
    (DomainPack, pack_kwargs, {"target_type": ""}),
    (DomainPack, pack_kwargs, {"options": ("yes",)}),
    (DomainPack, pack_kwargs, {"options": ("yes", "yes")}),
    (DomainPack, pack_kwargs, {"options": "yesno"}),
    (DomainPack, pack_kwargs, {"horizon_seconds": 0}),
    (DomainPack, pack_kwargs, {"horizon_seconds": True}),
    (DomainPack, pack_kwargs, {"version": " v1"}),
    (PredictionRequest, request_kwargs, {"tenant_id": ""}),
    (PredictionRequest, request_kwargs, {"issued_at": NAIVE}),
    (PredictionRequest, request_kwargs, {"observation_cutoff": NAIVE}),
    (PredictionRequest, request_kwargs, {"issued_at": PLUS2}),
    (PredictionRequest, request_kwargs, {"issued_at": "2026-01-01T12:00:00+00:00"}),
    (PredictionRequest, request_kwargs, {"observation_cutoff": T0 + timedelta(seconds=1)}),
    (FeatureSnapshot, feature_kwargs, {"tenant_id": ""}),
    (FeatureSnapshot, feature_kwargs, {"event_time": NAIVE}),
    (FeatureSnapshot, feature_kwargs, {"available_at": NAIVE}),
    (FeatureSnapshot, feature_kwargs, {"event_time": CUTOFF + timedelta(seconds=1)}),
    (FeatureSnapshot, feature_kwargs, {"value": float("nan")}),
    (FeatureSnapshot, feature_kwargs, {"value": float("inf")}),
    (FeatureSnapshot, feature_kwargs, {"value": [1, 2]}),
    (AgentOutput, agent_kwargs, {"model_digest": "nothex"}),
    (AgentOutput, agent_kwargs, {"created_at": NAIVE}),
    (ForecastSnapshot, forecast_kwargs, {"tenant_id": ""}),
    (ForecastSnapshot, forecast_kwargs, {"issued_at": NAIVE}),
    (ForecastSnapshot, forecast_kwargs, {"observation_cutoff": NAIVE}),
    (ForecastSnapshot, forecast_kwargs, {"revision": 0}),
    (ForecastSnapshot, forecast_kwargs, {"revision": True}),
    (ForecastSnapshot, forecast_kwargs, {"revision": 1.0}),
    (ForecastSnapshot, forecast_kwargs, {"options": ("yes",)}),
    (ForecastSnapshot, forecast_kwargs, {"horizon_seconds": 0}),
    (ForecastSnapshot, forecast_kwargs, {"baseline_digest": None}),
    (ForecastSnapshot, forecast_kwargs, {"model_digest": "abc"}),
    (ForecastSnapshot, forecast_kwargs, {"data_digest": "A" * 64}),
    (ForecastSnapshot, forecast_kwargs, {"provenance_digest": "g" * 64}),
    (OutcomeRecord, outcome_kwargs, {"tenant_id": ""}),
    (OutcomeRecord, outcome_kwargs, {"observed_at": NAIVE}),
    (OutcomeRecord, outcome_kwargs, {"known_at": NAIVE}),
    (OutcomeRecord, outcome_kwargs, {"known_at": T0, "observed_at": T0 + timedelta(hours=1)}),
]


@pytest.mark.parametrize("cls,fn,over", INVALID)
def test_invalid_fixtures_rejected(cls, fn, over):
    with pytest.raises(ContractError):
        cls(**fn(**over))


@pytest.mark.parametrize("cls,fn", [
    (DomainPack, pack_kwargs), (PredictionRequest, request_kwargs),
    (FeatureSnapshot, feature_kwargs), (AgentOutput, agent_kwargs),
    (ForecastSnapshot, forecast_kwargs), (OutcomeRecord, outcome_kwargs),
])
def test_missing_field_rejected(cls, fn):
    kw = fn()
    kw.pop("tenant_id")
    with pytest.raises(TypeError):
        cls(**kw)


# ---- digests --------------------------------------------------------------

def test_canonical_bytes_exact():
    assert canonical_bytes({"b": 1, "a": "é"}) == b'{"a":"\xc3\xa9","b":1}'


def test_sha256_matches_hashlib():
    obj = {"z": [1, 2, {"y": None}], "a": "é"}
    assert sha256_hex(obj) == hashlib.sha256(canonical_bytes(obj)).hexdigest()
    assert sha256_hex({"a": 1, "b": 2}) == sha256_hex({"b": 2, "a": 1})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), {"x": [math.nan]}])
def test_canonical_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        canonical_bytes(bad)


def test_record_digest_stable_and_order_independent():
    a = make_forecast({"yes": 0.6, "no": 0.4})
    b = make_forecast({"no": 0.4, "yes": 0.6})
    assert a == b
    assert a.digest() == b.digest() == make_forecast().digest()
    assert len(a.digest()) == 64


def test_record_digest_changes_with_content_and_kind():
    base = make_forecast()
    assert base.digest() != make_forecast(revision=2).digest()
    assert base.digest() != make_forecast({"yes": 0.7, "no": 0.3}).digest()
    assert base.digest() != make_forecast(model_digest=d("f")).digest()
    assert make_pack().digest() != make_pack(version="v2").digest()


# ---- probability validation ----------------------------------------------

@pytest.mark.parametrize("probs", [
    {},
    {"yes": 1.0},
    {"yes": 0.9, "no": 0.0},
    {"yes": 1.1, "no": -0.1},
    {"yes": float("nan"), "no": 0.5},
    {"yes": float("inf"), "no": 0.0},
    {"yes": True, "no": 0.0},
    {"yes": "0.6", "no": 0.4},
    {"yes": 0.5, "no": 0.5, "maybe": 0.0},
    {"yes": 0.5, "other": 0.5},
    {"yes": 0.5 + 2e-9, "no": 0.5},
])
def test_forecast_probabilities_rejected(probs):
    with pytest.raises(ContractError):
        make_forecast(probs)


def test_empty_probs_not_replaced_by_default_and_none_rejected():
    with pytest.raises(ContractError):
        make_forecast(probs={})
    kw = forecast_kwargs()
    kw["probabilities"] = None
    with pytest.raises(ContractError):
        ForecastSnapshot(**kw)
    assert dict(make_forecast(probs=None).probabilities) == {"no": 0.4, "yes": 0.6}


def test_probability_tolerance_boundary_and_zero_allowed():
    make_forecast({"yes": 0.5 + 5e-10, "no": 0.5})
    make_forecast({"yes": 1.0, "no": 0.0})
    make_forecast({"yes": 1, "no": 0})


@pytest.mark.parametrize("probs", [{}, {"yes": 1.0}, {"yes": 0.5, "no": 0.6}])
def test_agent_output_probabilities_rejected(probs):
    with pytest.raises(ContractError):
        make_agent(probs)


# ---- immutability ---------------------------------------------------------

def test_records_are_frozen_and_copy_inputs():
    src = {"yes": 0.6, "no": 0.4}
    fc = make_forecast(src)
    src["yes"] = 0.0
    assert dict(fc.probabilities)["yes"] == 0.6
    with pytest.raises(FrozenInstanceError):
        fc.revision = 2
    with pytest.raises(FrozenInstanceError):
        fc.probabilities = ()
    with pytest.raises(FrozenInstanceError):
        make_pack().version = "v2"
    assert isinstance(fc.probabilities, tuple)


def test_replace_revalidates():
    with pytest.raises(ContractError):
        replace(make_forecast(), revision=0)
    assert replace(make_forecast(), revision=2).revision == 2


# ---- leakage --------------------------------------------------------------

def test_feature_at_cutoff_allowed():
    ledger = seeded()
    ledger.put_feature(make_feature(available_at=CUTOFF))
    assert len(ledger.features_for("t1", "req-1")) == 1


@pytest.mark.parametrize("available_at", [
    CUTOFF + timedelta(seconds=1),
    T0,
    T0 + timedelta(seconds=1),
    T0 + timedelta(days=5),
])
def test_feature_after_cutoff_is_leakage(available_at):
    ledger = seeded()
    with pytest.raises(LeakageError):
        ledger.put_feature(make_feature(available_at=available_at))
    assert ledger.features_for("t1", "req-1") == ()


@pytest.mark.parametrize("known_at", [T0 - timedelta(days=1), T0])
def test_outcome_known_by_issue_time_is_leakage(known_at):
    ledger = ready()
    with pytest.raises(LeakageError):
        ledger.put_outcome(make_outcome(known_at=known_at, observed_at=known_at))
    assert ledger.get_outcome("t1", "o-1") is None


# ---- tenant isolation -----------------------------------------------------

def test_cross_tenant_references_refused():
    ledger = ready("t1")
    with pytest.raises(UnknownReferenceError):
        ledger.put_request(make_request(tenant_id="t2"))
    with pytest.raises(UnknownReferenceError):
        ledger.put_feature(make_feature(tenant_id="t2"))
    with pytest.raises(UnknownReferenceError):
        ledger.put_agent_output(make_agent(tenant_id="t2"))
    with pytest.raises(UnknownReferenceError):
        ledger.put_forecast(make_forecast(tenant_id="t2"))
    with pytest.raises(UnknownReferenceError):
        ledger.put_outcome(make_outcome(tenant_id="t2"))


def test_cross_tenant_reads_return_nothing():
    ledger = ready()
    assert ledger.get_request("t2", "req-1") is None
    assert ledger.get_forecast("t2", "fc-1") is None
    assert ledger.get_pack("t2", "pack-1", "v1") is None
    assert ledger.forecasts_for("t2", "req-1") == ()
    assert ledger.features_for("t2", "req-1") == ()
    assert ledger.get_forecast("t1", "fc-1") is not None


def test_same_ids_in_two_tenants_are_independent():
    ledger = ready("t1")
    ready_t2 = ready("t2")
    for t in ("t1", "t2"):
        ledger.put_pack(make_pack(tenant_id=t))
    ledger.put_request(make_request(tenant_id="t2"))
    ledger.put_forecast(make_forecast({"yes": 0.9, "no": 0.1}, tenant_id="t2"))
    assert dict(ledger.get_forecast("t1", "fc-1").probabilities)["yes"] == 0.6
    assert dict(ledger.get_forecast("t2", "fc-1").probabilities)["yes"] == 0.9
    assert ready_t2 is not ledger


# ---- idempotency and conflicts -------------------------------------------

def test_idempotent_retries_return_stored_record():
    ledger = ready()
    fc = make_forecast()
    assert ledger.put_forecast(fc) is ledger.get_forecast("t1", "fc-1")
    assert len(ledger.forecasts_for("t1", "req-1")) == 1
    assert ledger.put_pack(make_pack()) == make_pack()
    assert ledger.put_request(make_request()) == make_request()
    f = make_feature()
    ledger.put_feature(f)
    ledger.put_feature(make_feature())
    assert len(ledger.features_for("t1", "req-1")) == 1
    o = make_outcome()
    ledger.put_outcome(o)
    assert ledger.put_outcome(make_outcome()) == o


def test_conflicting_duplicates_refused():
    ledger = ready()
    with pytest.raises(ConflictError):
        ledger.put_pack(make_pack(options=("yes", "no", "maybe")))
    with pytest.raises(ConflictError):
        ledger.put_request(make_request(issued_at=T0 + timedelta(seconds=1)))
    with pytest.raises(ConflictError):
        ledger.put_forecast(make_forecast({"yes": 0.7, "no": 0.3}))
    ledger.put_feature(make_feature())
    with pytest.raises(ConflictError):
        ledger.put_feature(make_feature(value=0.99))
    ledger.put_outcome(make_outcome())
    with pytest.raises(ConflictError):
        ledger.put_outcome(make_outcome(resolved_option="no"))
    assert dict(ledger.get_forecast("t1", "fc-1").probabilities)["yes"] == 0.6
    assert ledger.get_outcome("t1", "o-1").resolved_option == "yes"


def test_second_outcome_for_same_forecast_refused():
    ledger = ready()
    ledger.put_outcome(make_outcome())
    with pytest.raises(ConflictError):
        ledger.put_outcome(make_outcome(outcome_id="o-2"))
    assert ledger.get_outcome("t1", "o-2") is None


# ---- immutable revisions --------------------------------------------------

def test_revisions_are_append_only_and_contiguous():
    ledger = ready()
    ledger.put_forecast(make_forecast({"yes": 0.7, "no": 0.3}, forecast_id="fc-2", revision=2))
    assert [f.revision for f in ledger.forecasts_for("t1", "req-1")] == [1, 2]
    assert dict(ledger.get_forecast("t1", "fc-1").probabilities)["yes"] == 0.6
    with pytest.raises(ConflictError):
        ledger.put_forecast(make_forecast(forecast_id="fc-3", revision=2))
    with pytest.raises(ConflictError):
        ledger.put_forecast(make_forecast(forecast_id="fc-4", revision=4))
    with pytest.raises(ConflictError):
        ledger.put_forecast(make_forecast(forecast_id="fc-5", revision=1))
    assert ledger.get_forecast("t1", "fc-3") is None
    assert len(ledger.forecasts_for("t1", "req-1")) == 2


def test_first_forecast_must_be_revision_one():
    ledger = seeded()
    with pytest.raises(ConflictError):
        ledger.put_forecast(make_forecast(revision=2))


def test_pack_versions_are_distinct_and_immutable():
    ledger = seeded()
    ledger.put_pack(make_pack(version="v2", options=("yes", "no", "maybe")))
    assert ledger.get_pack("t1", "pack-1", "v1").options == OPTS
    assert ledger.get_pack("t1", "pack-1", "v2").options == ("yes", "no", "maybe")


# ---- reference consistency -----------------------------------------------

def test_request_must_match_pack():
    ledger = Ledger()
    ledger.put_pack(make_pack())
    with pytest.raises(MismatchError):
        ledger.put_request(make_request(horizon_seconds=10))
    with pytest.raises(UnknownReferenceError):
        ledger.put_request(make_request(pack_version="v9"))


def test_forecast_must_match_request():
    ledger = seeded()
    with pytest.raises(MismatchError):
        ledger.put_forecast(make_forecast(options=("yes", "no", "maybe"),
                                          probs={"yes": 0.5, "no": 0.5, "maybe": 0.0}))
    with pytest.raises(MismatchError):
        ledger.put_forecast(make_forecast(issued_at=T0 + timedelta(hours=1)))
    with pytest.raises(UnknownReferenceError):
        ledger.put_forecast(make_forecast(request_id="nope"))


def test_agent_output_must_match_request_options():
    ledger = seeded()
    ledger.put_agent_output(make_agent())
    with pytest.raises(MismatchError):
        ledger.put_agent_output(make_agent({"yes": 0.5, "no": 0.3, "maybe": 0.2}, output_id="a-2"))


# ---- outcome statuses -----------------------------------------------------

@pytest.mark.parametrize("status,option", [
    ("RESOLVED", "no"),
    ("LATE", "yes"),
    ("UNRESOLVED", None),
    ("CANCELLED", None),
])
def test_outcome_statuses_accepted(status, option):
    ledger = ready()
    stored = ledger.put_outcome(make_outcome(status=status, resolved_option=option))
    assert stored.status is OutcomeStatus(status)
    assert stored.resolved_option == option


def test_status_enum_values():
    assert {s.value for s in OutcomeStatus} == {"RESOLVED", "UNRESOLVED", "CANCELLED", "LATE"}
    assert make_outcome(status=OutcomeStatus.LATE).status is OutcomeStatus.LATE


@pytest.mark.parametrize("over", [
    {"status": "RESOLVED", "resolved_option": None},
    {"status": "LATE", "resolved_option": None},
    {"status": "UNRESOLVED", "resolved_option": "yes"},
    {"status": "CANCELLED", "resolved_option": "yes"},
    {"status": "resolved"},
    {"status": "PENDING"},
    {"status": None},
    {"status": 1},
])
def test_outcome_status_rules_rejected(over):
    with pytest.raises(ContractError):
        make_outcome(**over)


def test_outcome_option_must_be_forecast_option():
    ledger = ready()
    with pytest.raises(MismatchError):
        ledger.put_outcome(make_outcome(resolved_option="maybe"))
    assert ledger.get_outcome("t1", "o-1") is None
