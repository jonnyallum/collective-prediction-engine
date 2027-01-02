import dataclasses
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    ModelLifecycleEvent, ModelRegistration, ModelRegistry, RegistryConflictError,
    RegistryError, digest,
)

T0 = datetime(2027, 1, 2, tzinfo=timezone.utc)
T1 = T0 + timedelta(days=1)
T2 = T0 + timedelta(days=2)


def reg(model_id="m", version="1", **kw):
    args = dict(model_id=model_id, version=version, domain="football", owner="alice",
                artifact_digest="a", protocol_digest="p", dataset_digest="d", registered_at=T0)
    args.update(kw)
    return ModelRegistration(**args)


def event_kw(**kw):
    args = dict(model_id="m", version="1", action="REGISTER", from_status="NONE",
                to_status="EXPERIMENT", actor="alice", evidence_digest="e", occurred_at=T0)
    args.update(kw)
    return args


def registry_at(status):
    r = ModelRegistry()
    r.register(reg(), "alice", "e0")
    if status in ("SHADOW", "APPROVED"):
        r.promote_shadow("m", "1", "bob", "e1", T1)
    if status == "APPROVED":
        r.approve("m", "1", "carol", "e2", T2)
    if status == "RETIRED":
        r.retire("m", "1", "dave", "e3", T2)
    return r


def test_error_hierarchy():
    assert issubclass(RegistryError, ValueError)
    assert issubclass(RegistryConflictError, RegistryError)


@pytest.mark.parametrize("name", [
    "model_id", "version", "domain", "owner", "artifact_digest", "protocol_digest",
    "dataset_digest",
])
@pytest.mark.parametrize("bad", ["", 1, None])
def test_registration_rejects_bad_strings(name, bad):
    with pytest.raises(RegistryError):
        reg(**{name: bad})


@pytest.mark.parametrize("bad", [
    datetime(2027, 1, 2), datetime(2027, 1, 2, tzinfo=timezone(timedelta(hours=1))),
    "2027-01-02", None,
])
def test_registration_rejects_bad_time(bad):
    with pytest.raises(RegistryError):
        reg(registered_at=bad)


def test_registration_digest_canonical_and_frozen():
    r = reg()
    body = {f.name: getattr(r, f.name) for f in dataclasses.fields(r) if f.name != "digest"}
    assert r.digest == digest(body)
    assert r.digest == reg().digest
    assert r.digest != reg(owner="bob").digest
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.owner = "bob"
    with pytest.raises(TypeError):
        ModelRegistration(**{**dataclasses.asdict(r)})


@pytest.mark.parametrize("name", ["model_id", "version", "actor", "evidence_digest"])
def test_event_rejects_empty_strings(name):
    with pytest.raises(RegistryError):
        ModelLifecycleEvent(**event_kw(**{name: ""}))


@pytest.mark.parametrize("kw", [
    {"action": "DEPLOY"}, {"from_status": "LIVE"}, {"to_status": "LIVE"},
    {"occurred_at": datetime(2027, 1, 2)},
    {"occurred_at": datetime(2027, 1, 2, tzinfo=timezone(timedelta(hours=2)))},
])
def test_event_rejects_invalid(kw):
    with pytest.raises(RegistryError):
        ModelLifecycleEvent(**event_kw(**kw))


def test_event_digest_canonical():
    e = ModelLifecycleEvent(**event_kw())
    body = {f.name: getattr(e, f.name) for f in dataclasses.fields(e) if f.name != "digest"}
    assert e.digest == digest(body)
    assert e.digest != ModelLifecycleEvent(**event_kw(actor="bob")).digest
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.actor = "bob"


def test_register_creates_experiment_event():
    r = ModelRegistry()
    e = r.register(reg(), "alice", "e0")
    assert (e.action, e.from_status, e.to_status) == ("REGISTER", "NONE", "EXPERIMENT")
    assert e.occurred_at == T0 and e.actor == "alice" and e.evidence_digest == "e0"
    assert r.status("m", "1") == "EXPERIMENT"
    assert r.register(reg(), "x", "y", T2) is e
    r2 = ModelRegistry()
    assert r2.register(reg(), "alice", "e0", T2).occurred_at == T2


def test_register_requires_registration_and_actor():
    r = ModelRegistry()
    with pytest.raises(RegistryError):
        r.register("m", "alice", "e")
    with pytest.raises(RegistryError):
        r.register(reg(), "", "e")
    with pytest.raises(RegistryError):
        r.register(reg(), "alice", "")
    assert r.registrations() == ()
    with pytest.raises(RegistryError):
        r.status("m", "1")


def test_register_idempotent_and_conflict():
    r = ModelRegistry()
    first = r.register(reg(), "alice", "e0")
    assert r.register(reg(), "alice", "e0") is first
    assert len(r.registrations()) == 1 and len(r.history("m", "1")) == 1
    with pytest.raises(RegistryConflictError):
        r.register(reg(artifact_digest="other"), "alice", "e0")
    assert r.registrations() == (reg(),)


def test_register_after_lifecycle_still_idempotent():
    r = registry_at("SHADOW")
    assert r.register(reg(), "alice", "e0").action == "REGISTER"
    assert r.status("m", "1") == "SHADOW"


def test_domain_owner_immutable_across_versions():
    r = ModelRegistry()
    r.register(reg(), "alice", "e0")
    r.register(reg(version="2", artifact_digest="a2"), "alice", "e0")
    with pytest.raises(RegistryConflictError):
        r.register(reg(version="3", domain="racing"), "alice", "e0")
    with pytest.raises(RegistryConflictError):
        r.register(reg(version="3", owner="bob"), "alice", "e0")
    r.register(reg(model_id="other", domain="racing", owner="bob"), "bob", "e0")
    assert [x.version for x in r.registrations() if x.model_id == "m"] == ["1", "2"]
    with pytest.raises(RegistryError):
        r.status("m", "3")


def test_transitions_history_status():
    r = ModelRegistry()
    r.register(reg(), "alice", "e0")
    s = r.promote_shadow("m", "1", "bob", "e1", T1)
    a = r.approve("m", "1", "carol", "e2", T2)
    t = r.retire("m", "1", "dave", "e3", T2)
    assert [(e.action, e.from_status, e.to_status) for e in r.history("m", "1")] == [
        ("REGISTER", "NONE", "EXPERIMENT"), ("PROMOTE_SHADOW", "EXPERIMENT", "SHADOW"),
        ("APPROVE", "SHADOW", "APPROVED"), ("RETIRE", "APPROVED", "RETIRED"),
    ]
    assert r.history("m", "1")[1:] == (s, a, t)
    assert isinstance(r.history("m", "1"), tuple)
    assert r.status("m", "1") == "RETIRED"


@pytest.mark.parametrize("start", ["EXPERIMENT", "SHADOW", "APPROVED"])
def test_retire_from_any_live_status(start):
    r = registry_at(start)
    assert r.retire("m", "1", "dave", "e3", T2).from_status == start
    assert r.status("m", "1") == "RETIRED"


def test_versions_are_independent():
    r = registry_at("SHADOW")
    r.register(reg(version="2"), "alice", "e0")
    assert r.status("m", "2") == "EXPERIMENT"
    assert r.status("m", "1") == "SHADOW"


def test_forbidden_transitions():
    r = registry_at("EXPERIMENT")
    before = r.history("m", "1")
    with pytest.raises(RegistryError):
        r.approve("m", "1", "carol", "e2", T2)
    assert r.history("m", "1") == before
    assert r.status("m", "1") == "EXPERIMENT"
    r = registry_at("APPROVED")
    with pytest.raises(RegistryError):
        r.promote_shadow("m", "1", "bob", "new-evidence", T2)
    assert r.status("m", "1") == "APPROVED"
    assert len(r.history("m", "1")) == 3


def test_unknown_version_errors():
    r = registry_at("EXPERIMENT")
    for call in (
        lambda: r.promote_shadow("m", "9", "a", "e", T1),
        lambda: r.approve("nope", "1", "a", "e", T1),
        lambda: r.retire("m", "9", "a", "e", T1),
        lambda: r.status("m", "9"),
        lambda: r.history("m", "9"),
    ):
        with pytest.raises(RegistryError):
            call()


def test_retired_is_terminal():
    r = registry_at("RETIRED")
    for call in (
        lambda: r.promote_shadow("m", "1", "bob", "e1", T1),
        lambda: r.approve("m", "1", "carol", "e2", T2),
        lambda: r.retire("m", "1", "dave", "other", T2),
    ):
        with pytest.raises(RegistryError):
            call()
    with pytest.raises(RegistryConflictError):
        r.register(reg(artifact_digest="new"), "alice", "e0")
    assert r.status("m", "1") == "RETIRED"
    assert len(r.history("m", "1")) == 2


def test_transition_requires_actor_evidence_and_utc():
    r = registry_at("EXPERIMENT")
    for args in (("", "e", T1), ("bob", "", T1), ("bob", "e", datetime(2027, 1, 3))):
        with pytest.raises(RegistryError):
            r.promote_shadow("m", "1", *args)
    assert r.status("m", "1") == "EXPERIMENT"


def test_duplicate_action_idempotent_or_conflict():
    r = registry_at("SHADOW")
    first = r.history("m", "1")[1]
    assert r.promote_shadow("m", "1", "bob", "e1", T1) is first
    assert len(r.history("m", "1")) == 2
    for args in (("eve", "e1", T1), ("bob", "other", T1), ("bob", "e1", T2)):
        with pytest.raises(RegistryConflictError):
            r.promote_shadow("m", "1", *args)
    ap = r.approve("m", "1", "carol", "e2", T2)
    assert r.approve("m", "1", "carol", "e2", T2) is ap
    with pytest.raises(RegistryConflictError):
        r.approve("m", "1", "carol", "e9", T2)
    rt = r.retire("m", "1", "dave", "e3", T2)
    assert r.retire("m", "1", "dave", "e3", T2) is rt
    with pytest.raises(RegistryConflictError):
        r.retire("m", "1", "dave", "e4", T2)
    assert len(r.history("m", "1")) == 4


def test_snapshot():
    r = ModelRegistry()
    assert r.snapshot() == {}
    r1 = reg()
    r.register(r1, "alice", "e0")
    r2 = reg(version="2")
    r.register(r2, "alice", "e0")
    p = r.promote_shadow("m", "1", "bob", "e1", T1)
    snap = r.snapshot()
    assert list(snap) == ["m@1", "m@2"]
    assert snap["m@1"] == {
        "status": "SHADOW", "registration_digest": r1.digest, "latest_event_digest": p.digest,
    }
    assert snap["m@2"]["status"] == "EXPERIMENT"
    assert snap["m@2"]["latest_event_digest"] == r.history("m", "2")[0].digest
    assert r.snapshot() == snap


def test_returned_views_do_not_mutate_registry():
    r = registry_at("SHADOW")
    snap = r.snapshot()
    snap["m@1"]["status"] = "APPROVED"
    snap["x@1"] = {}
    assert r.status("m", "1") == "SHADOW"
    assert r.snapshot()["m@1"]["status"] == "SHADOW"
    assert "x@1" not in r.snapshot()
    hist = r.history("m", "1")
    regs = r.registrations()
    with pytest.raises(TypeError):
        hist[0] = None
    with pytest.raises(AttributeError):
        hist.append(None)
    with pytest.raises(AttributeError):
        regs.append(None)
    assert len(r.history("m", "1")) == 2 and len(r.registrations()) == 1
