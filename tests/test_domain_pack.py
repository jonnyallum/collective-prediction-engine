import dataclasses
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    DomainPackConflictError, DomainPackError, DomainPackRegistry,
    DomainPackSpec, PredictionEnvelope, PredictionEnvelopeError,
    validate_prediction_for_pack,
)

T0 = datetime(2027, 1, 2, tzinfo=timezone.utc)
T1 = T0 + timedelta(days=1)
T2 = T0 + timedelta(days=2)


def pack(**kw):
    args = dict(domain_id="bids", version="1", title="Bids", description="Bid confidence",
                prediction_kind="binary", outcome_fields=["won"], metrics=["brier"])
    args.update(kw)
    return DomainPackSpec(**args)


def env(**kw):
    args = dict(prediction_id="p1", domain_id="bids", domain_version="1", subject_id="s1",
                event_time=T2, cutoff=T0, issued_at=T1, payload={"yes": 0.25, "no": 0.75},
                model_label="m", model_version="1", data_digest="d", provenance_digest="pr")
    args.update(kw)
    return PredictionEnvelope(**args)


def test_pack_valid_and_digest():
    p = pack()
    assert p.outcome_fields == ("won",) and p.metrics == ("brier",)
    assert p.advisory_only is True
    assert p.digest == pack().digest
    assert p.digest != pack(title="Other").digest
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.title = "x"


@pytest.mark.parametrize("kw", [
    {"domain_id": ""}, {"version": 1}, {"title": ""}, {"description": None},
    {"prediction_kind": "other"}, {"outcome_fields": []}, {"outcome_fields": "won"},
    {"outcome_fields": ["a", "a"]}, {"metrics": [""]}, {"metrics": []},
    {"metrics": [1]}, {"metrics": 5}, {"advisory_only": False}, {"advisory_only": 1},
])
def test_pack_invalid(kw):
    with pytest.raises(DomainPackError):
        pack(**kw)


def test_registry_idempotent_and_conflict():
    r = DomainPackRegistry()
    p = pack()
    assert r.register(p) is p
    assert r.register(pack()) is p
    assert len(r.packs()) == 1
    with pytest.raises(DomainPackConflictError):
        r.register(pack(title="Changed"))
    with pytest.raises(DomainPackError):
        r.register("nope")


def test_registry_kind_immutable_across_versions():
    r = DomainPackRegistry()
    r.register(pack())
    with pytest.raises(DomainPackConflictError):
        r.register(pack(version="2", prediction_kind="regression"))
    assert r.versions("bids") == ("1",)
    r.register(pack(version="2", title="v2"))
    assert r.versions("bids") == ("1", "2")


def test_registry_get_versions_packs_snapshot():
    r = DomainPackRegistry()
    a, b = pack(), pack(domain_id="loc", prediction_kind="ranking", metrics=["ndcg", "map"])
    r.register(a)
    r.register(b)
    assert r.get("bids", "1") is a
    with pytest.raises(DomainPackError):
        r.get("bids", "9")
    assert r.versions("missing") == ()
    assert r.packs() == (a, b)
    assert r.snapshot() == {
        "bids@1": {"prediction_kind": "binary", "metrics": ("brier",), "digest": a.digest},
        "loc@1": {"prediction_kind": "ranking", "metrics": ("ndcg", "map"), "digest": b.digest},
    }


def test_envelope_valid_and_digest():
    e = env()
    assert e.payload == {"yes": 0.25, "no": 0.75}
    assert env().digest == e.digest
    assert env(subject_id="s2").digest != e.digest
    assert env(payload={"yes": 1, "no": 0}).payload["yes"] == 1.0
    assert isinstance(env(payload={"yes": 1, "no": 0}).payload["yes"], float)
    with pytest.raises(TypeError):
        e.payload["yes"] = 0.5
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.subject_id = "x"


def test_envelope_payload_copied():
    src = {"yes": 0.5, "no": 0.5}
    e = env(payload=src)
    src["yes"] = 0.9
    assert e.payload["yes"] == 0.5


def test_envelope_equal_times_allowed():
    env(cutoff=T0, issued_at=T0, event_time=T0)


@pytest.mark.parametrize("kw", [
    {"prediction_id": ""}, {"domain_id": ""}, {"domain_version": ""}, {"subject_id": ""},
    {"model_label": ""}, {"model_version": ""}, {"data_digest": ""}, {"provenance_digest": ""},
    {"event_time": datetime(2027, 1, 5)}, {"cutoff": "x"},
    {"issued_at": datetime(2027, 1, 3, tzinfo=timezone(timedelta(hours=1)))},
    {"cutoff": T1 + timedelta(seconds=1)}, {"issued_at": T2 + timedelta(seconds=1)},
    {"payload": {}}, {"payload": [("a", 1)]}, {"payload": {"": 1.0}}, {"payload": {1: 1.0}},
    {"payload": {"a": True}}, {"payload": {"a": "1"}}, {"payload": {"a": float("nan")}},
    {"payload": {"a": float("inf")}}, {"payload": {"a": 10 ** 400}},
])
def test_envelope_invalid(kw):
    with pytest.raises(PredictionEnvelopeError):
        env(**kw)


def test_envelope_error_is_domain_pack_error():
    assert issubclass(PredictionEnvelopeError, DomainPackError)
    assert issubclass(DomainPackConflictError, DomainPackError)


def test_validate_binary():
    assert validate_prediction_for_pack(env(), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(payload={"a": 0.3, "b": 0.3, "c": 0.4}), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(payload={"a": 1.0}), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(payload={"a": 0.5, "b": 0.6}), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(payload={"a": -0.5, "b": 1.5}), pack())
    assert validate_prediction_for_pack(env(payload={"a": 0.5, "b": 0.5 + 1e-10}), pack())


def test_validate_multiclass():
    p = pack(prediction_kind="multiclass")
    assert validate_prediction_for_pack(env(payload={"a": 0.2, "b": 0.3, "c": 0.5}), p)
    for bad in ({"a": 1.0}, {"a": 0.2, "b": 0.2, "c": 0.2}, {"a": -0.1, "b": 0.6, "c": 0.5}):
        with pytest.raises(DomainPackError):
            validate_prediction_for_pack(env(payload=bad), p)


def test_validate_ranking_and_regression():
    for kind in ("ranking", "regression"):
        p = pack(prediction_kind=kind)
        assert validate_prediction_for_pack(env(payload={"a": -3.5, "b": 100.0, "c": 7}), p)
        assert validate_prediction_for_pack(env(payload={"x": 2.0}), p)


def test_validate_mismatch_and_types():
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(domain_id="other"), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(domain_version="2"), pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack({}, pack())
    with pytest.raises(DomainPackError):
        validate_prediction_for_pack(env(), object())


def test_validate_no_mutation():
    e, p = env(), pack()
    e_before, p_before = (e.digest, dict(e.payload)), p.digest
    validate_prediction_for_pack(e, p)
    assert (e.digest, dict(e.payload)) == e_before
    assert p.digest == p_before
    r = DomainPackRegistry()
    r.register(p)
    snap = r.snapshot()
    snap["bids@1"]["digest"] = "tampered"
    assert r.snapshot()["bids@1"]["digest"] == p.digest
