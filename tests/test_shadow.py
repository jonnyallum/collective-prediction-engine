from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from cpe import (Fixture, ShadowConflictError, ShadowError, ShadowForecast, ShadowLedger,
                 UpcomingFixture)

K = datetime(2024, 1, 1, 15, tzinfo=timezone.utc)
P = {"home": 0.5, "draw": 0.3, "away": 0.2}
W = {"a": 0.5, "b": 0.5}


def up(fid="f1", kickoff=K, home="H", away="A"):
    return UpcomingFixture(fid, kickoff, home, away)


def fc(fixture=None, label="m", version="1", probs=P, cutoff=None, issued=None, vid="v0"):
    fixture = fixture or up()
    return ShadowForecast(fixture, label, version, probs, P,
                          cutoff or fixture.kickoff - timedelta(hours=1),
                          issued or fixture.kickoff - timedelta(seconds=1), vid, "md", "dd", "pd")


def final(hg, ag, fid="f1", home="H", away="A", kickoff=K):
    return Fixture(fid, kickoff, home, away, hg, ag)


def test_fixture_validation():
    with pytest.raises(ShadowError):
        up(home="A", away="A")
    with pytest.raises(ShadowError):
        up(home=" ")
    with pytest.raises(ShadowError):
        up(kickoff=datetime(2024, 1, 1, 15))
    with pytest.raises(ShadowError):
        up(kickoff=K.astimezone(timezone(timedelta(hours=1))))


def test_timing_and_probability_validation():
    led = ShadowLedger(W)
    with pytest.raises(ShadowError):
        led.issue(fc(cutoff=K - timedelta(seconds=1), issued=K - timedelta(hours=1)))
    with pytest.raises(ShadowError):
        led.issue(fc(issued=K + timedelta(seconds=1)))
    with pytest.raises(ShadowError):
        led.issue(fc(probs={"home": 0.5, "draw": 0.3, "away": 0.3}))
    with pytest.raises(ShadowError):
        led.issue(fc(probs={"home": 0.5, "draw": 0.5}))
    with pytest.raises(ShadowError):
        led.issue(fc(cutoff=datetime(2024, 1, 1, 10)))
    assert led.issue(fc(issued=K)).issued_at == K  # issued exactly at kickoff is allowed
    assert len(led.forecasts) == 1


def test_wrong_weight_version_refused():
    with pytest.raises(ShadowError):
        ShadowLedger(W).issue(fc(vid="v9"))


def test_idempotent_and_conflicting_duplicates():
    led = ShadowLedger(W)
    a = led.issue(fc())
    assert led.issue(fc()) is a
    assert len(led.forecasts) == 1
    with pytest.raises(ShadowConflictError):
        led.issue(fc(probs={"home": 0.6, "draw": 0.2, "away": 0.2}))
    assert led.forecasts[0].probabilities["home"] == 0.5
    led.issue(fc(version="2", probs={"home": 0.6, "draw": 0.2, "away": 0.2}))
    assert len(led.forecasts) == 2
    with pytest.raises(ShadowConflictError):
        led.issue(fc(fixture=up(home="X"), label="other"))


def test_digest_binds_content_and_is_immutable():
    a, b = fc(), fc()
    assert a.digest == b.digest
    assert fc(probs={"home": 0.6, "draw": 0.2, "away": 0.2}).digest != a.digest
    assert fc(label="n").digest != a.digest
    with pytest.raises(Exception):
        a.model_label = "x"
    with pytest.raises(TypeError):
        a.probabilities["home"] = 1.0
    assert replace(a, model_digest="other").digest != a.digest


def test_resolution_rules():
    led = ShadowLedger(W)
    led.issue(fc())
    t = K + timedelta(hours=2)
    with pytest.raises(ShadowError):
        led.resolve("nope", "RESOLVED", t, final(1, 0))
    with pytest.raises(ShadowError):
        led.resolve("f1", "RESOLVED", K - timedelta(seconds=1), final(1, 0))
    with pytest.raises(ShadowError):
        led.resolve("f1", "RESOLVED", t, final(1, 0, home="Z"))
    with pytest.raises(ShadowError):
        led.resolve("f1", "RESOLVED", t, final(1, 0, kickoff=K + timedelta(days=1)))
    with pytest.raises(ShadowError):
        led.resolve("f1", "RESOLVED", t)
    with pytest.raises(ShadowError):
        led.resolve("f1", "WHATEVER", t, final(1, 0))
    with pytest.raises(ShadowError):
        led.resolve("f1", "CANCELLED", t, final(1, 0))
    out = led.resolve("f1", "LATE", t, final(0, 2))
    assert out.actual == "away" and out.status.value == "LATE"
    assert led.resolve("f1", "LATE", t, final(0, 2)) is out
    with pytest.raises(ShadowConflictError):
        led.resolve("f1", "RESOLVED", t, final(0, 2))
    with pytest.raises(ShadowError):
        led.issue(fc(version="2"))  # no issuing after an outcome


def test_scoring_excludes_unresolved_and_keeps_poor_forecasts():
    led = ShadowLedger(W)
    bad = {"home": 0.0, "draw": 0.0, "away": 1.0}
    for i in range(5):
        led.issue(fc(fixture=up(f"f{i}"), probs=bad))
    led.issue(fc(fixture=up("f5"), label="other"))
    t = K + timedelta(hours=2)
    led.resolve("f0", "RESOLVED", t, final(1, 0, "f0"))
    led.resolve("f1", "LATE", t, final(0, 0, "f1"))
    led.resolve("f2", "UNRESOLVED", t)
    led.resolve("f3", "CANCELLED", t)
    score = led.score()
    m = score["m"]
    assert m["counts"] == {"RESOLVED": 1, "LATE": 1, "UNRESOLVED": 1, "CANCELLED": 1,
                           "PENDING": 1}
    assert m["metrics"].n == 2
    assert m["metrics"].brier == pytest.approx(2.0)  # both confidently wrong, not dropped
    assert m["metrics"].accuracy == 0.0
    assert score["other"]["metrics"] is None
    assert score["other"]["counts"]["PENDING"] == 1


def test_weight_proposal_apply_rollback_append_only():
    led = ShadowLedger(W)
    v0 = led.current_version
    with pytest.raises(ShadowError):
        led.propose_weight_update("v0", {"a": 0.7, "b": 0.7}, "ev")
    with pytest.raises(ShadowError):
        led.propose_weight_update("v0", {"a": 1.0}, "ev")
    with pytest.raises(ShadowError):
        led.propose_weight_update("v0", {"a": 0.7, "b": 0.3}, " ")
    with pytest.raises(ShadowError):
        led.propose_weight_update("v9", {"a": 0.7, "b": 0.3}, "ev")
    p = led.propose_weight_update("v0", {"a": 0.7, "b": 0.3}, "ev")
    assert led.propose_weight_update("v0", {"a": 0.7, "b": 0.3}, "ev") is p
    assert led.current_version is v0  # proposing never promotes
    with pytest.raises(TypeError):
        p.weights["a"] = 0.0
    v1 = led.apply_proposal(p.digest)
    assert (v1.version_id, v1.parent_id, v1.action) == ("v1", "v0", "apply")
    assert dict(v1.weights) == {"a": 0.7, "b": 0.3}
    with pytest.raises(ShadowError):
        led.apply_proposal(p.digest)
    v2 = led.rollback("v0")
    assert (v2.version_id, v2.parent_id, v2.action) == ("v2", "v1", "rollback")
    assert dict(v2.weights) == W
    assert led.versions == (v0, v1, v2)
    with pytest.raises(ShadowError):
        led.rollback("v2")
    stale = led.propose_weight_update("v1", {"a": 0.1, "b": 0.9}, "ev2")
    with pytest.raises(ShadowConflictError):
        led.apply_proposal(stale.digest)
    assert len(led.versions) == 3
