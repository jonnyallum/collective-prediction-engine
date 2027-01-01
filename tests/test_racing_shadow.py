import math
from datetime import datetime, timedelta, timezone

import pytest

from cpe import (RacingForecastRecord, RacingShadowConflictError, RacingShadowError,
                 RacingShadowLedger, RacingShadowOutcome, RacingShadowStatus)

OFF = datetime(2027, 2, 1, 15, tzinfo=timezone.utc)
AFTER = OFF + timedelta(hours=1)


def rec(race="r1", label="m", version="1", probs=None, off=OFF, cutoff=None, issued=None):
    return RacingForecastRecord(
        race, off, cutoff or off - timedelta(hours=1), issued or off - timedelta(minutes=5),
        {"a": 0.5, "b": 0.3, "c": 0.2} if probs is None else probs, label, version, "dd", "pd")


def mkt(race="r1", probs=None, **kw):
    return rec(race, "market", "devig-v1", probs or {"a": 0.4, "b": 0.4, "c": 0.2}, **kw)


def test_record_validation_and_digest():
    r = rec()
    assert len(r.digest) == 64 and r.digest == rec().digest
    assert r.digest != rec(version="2").digest
    assert r.digest != rec(probs={"a": 0.6, "b": 0.2, "c": 0.2}).digest
    with pytest.raises(TypeError):
        r.probabilities["a"] = 1.0
    with pytest.raises(Exception):
        r.race_id = "x"
    for bad in (
        dict(race=""), dict(label=""), dict(version=""),
        dict(probs={"a": 0.5, "b": 0.4}), dict(probs={"a": 1.5, "b": -0.5}), dict(probs={}),
        dict(off=datetime(2027, 2, 1, 15)),
        dict(off=datetime(2027, 2, 1, 16, tzinfo=timezone(timedelta(hours=1)))),
        dict(cutoff=OFF - timedelta(minutes=1)),
        dict(issued=OFF + timedelta(seconds=1)),
    ):
        with pytest.raises(RacingShadowError):
            rec(**bad)
    with pytest.raises(RacingShadowError):
        RacingForecastRecord("r1", OFF, OFF, OFF, {"a": 1.0}, "m", "1", "", "pd")
    with pytest.raises(RacingShadowError):
        RacingForecastRecord("r1", OFF, OFF, OFF, {"a": 1.0}, "m", "1", "dd", "")


def test_outcome_validation_and_digest():
    o = RacingShadowOutcome("r1", "RESOLVED", AFTER, "a")
    assert o.status is RacingShadowStatus.RESOLVED
    assert o.digest == RacingShadowOutcome("r1", RacingShadowStatus.RESOLVED, AFTER, "a").digest
    assert o.digest != RacingShadowOutcome("r1", "LATE", AFTER, "a").digest
    assert RacingShadowOutcome("r1", "CANCELLED", AFTER).winner is None
    for args in (
        ("", "RESOLVED", AFTER, "a"), ("r1", "BOGUS", AFTER, "a"),
        ("r1", "RESOLVED", datetime(2027, 2, 1), "a"), ("r1", "RESOLVED", AFTER, None),
        ("r1", "LATE", AFTER, ""), ("r1", "UNRESOLVED", AFTER, "a"),
        ("r1", "CANCELLED", AFTER, "a"),
    ):
        with pytest.raises(RacingShadowError):
            RacingShadowOutcome(*args)


def test_issue_idempotent_and_conflict():
    led = RacingShadowLedger()
    led.issue(rec())
    led.issue(rec())
    assert len(led.forecasts) == 1
    with pytest.raises(RacingShadowConflictError):
        led.issue(rec(probs={"a": 0.6, "b": 0.2, "c": 0.2}))
    led.issue(rec(version="2", probs={"a": 0.6, "b": 0.2, "c": 0.2}))
    led.issue(mkt())
    assert len(led.forecasts) == 3
    with pytest.raises(RacingShadowError):
        led.issue("nope")


def test_issue_off_time_and_after_outcome():
    led = RacingShadowLedger()
    led.issue(rec())
    with pytest.raises(RacingShadowConflictError):
        led.issue(mkt(off=OFF + timedelta(minutes=10)))
    led.resolve("r1", "RESOLVED", AFTER, "a")
    with pytest.raises(RacingShadowError):
        led.issue(mkt())
    assert len(led.forecasts) == 1


def test_resolve_rules():
    led = RacingShadowLedger()
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", AFTER, "a")
    led.issue(rec())
    led.issue(mkt(probs={"a": 0.4, "b": 0.4, "c": 0.1, "d": 0.1}))
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", OFF - timedelta(seconds=1), "a")
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", datetime(2027, 2, 1, 16), "a")
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", AFTER, "d")
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", AFTER, "zz")
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "RESOLVED", AFTER)
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "CANCELLED", AFTER, "a")
    with pytest.raises(RacingShadowError):
        led.resolve("r1", "BOGUS", AFTER)
    assert not led.outcomes
    first = led.resolve("r1", "RESOLVED", OFF, "a")
    assert led.resolve("r1", "RESOLVED", OFF, "a") == first
    with pytest.raises(RacingShadowConflictError):
        led.resolve("r1", "RESOLVED", OFF, "b")
    with pytest.raises(RacingShadowConflictError):
        led.resolve("r1", "LATE", AFTER, "a")
    with pytest.raises(RacingShadowConflictError):
        led.resolve("r1", "UNRESOLVED", AFTER)
    assert len(led.outcomes) == 1


def ledger_with_races():
    led = RacingShadowLedger()
    for race in ("r1", "r2", "r3", "r4", "r5"):
        led.issue(rec(race))
    led.resolve("r1", "RESOLVED", AFTER, "a")
    led.resolve("r2", "LATE", AFTER + timedelta(days=1), "b")
    led.resolve("r3", "UNRESOLVED", AFTER)
    led.resolve("r4", "CANCELLED", AFTER)
    return led


def test_score_counts_and_metrics():
    rep = ledger_with_races().score()
    assert list(rep) == ["m@1"]
    assert rep["m@1"]["counts"] == {
        "RESOLVED": 1, "LATE": 1, "UNRESOLVED": 1, "CANCELLED": 1, "PENDING": 1}
    m = rep["m@1"]["metrics"]
    assert m["n"] == 2
    assert m["mean_log_loss"] == pytest.approx((-math.log(0.5) - math.log(0.3)) / 2)
    assert m["mean_winner_probability"] == pytest.approx(0.4)
    assert m["top_pick_accuracy"] == pytest.approx(0.5)
    assert m["mean_brier"] == pytest.approx(((0.25 + 0.09 + 0.04) + (0.25 + 0.49 + 0.04)) / 2)


def test_score_without_scored_races_has_no_metrics():
    led = RacingShadowLedger()
    led.issue(rec("r1"))
    led.issue(rec("r2"))
    led.resolve("r1", "CANCELLED", AFTER)
    rep = led.score()["m@1"]
    assert rep["metrics"] is None
    assert rep["counts"]["CANCELLED"] == 1 and rep["counts"]["PENDING"] == 1
    assert RacingShadowLedger().score() == {}


def compare_ledger(model_probs):
    led = RacingShadowLedger()
    for i in range(6):
        race = f"r{i}"
        led.issue(rec(race, probs=model_probs))
        led.issue(mkt(race))
        led.resolve(race, "RESOLVED" if i % 2 else "LATE", AFTER, "a")
    led.issue(rec("pending", probs=model_probs))
    led.issue(mkt("pending"))
    return led


def test_compare_sign():
    better = compare_ledger({"a": 0.7, "b": 0.2, "c": 0.1}).compare_to_baseline("m", "1")
    assert better["comparison"]["n"] == 6
    assert better["comparison"]["mean_difference"] == pytest.approx(math.log(0.4 / 0.7))
    assert better["comparison"]["mean_difference"] < 0
    assert better["comparison"]["samples"] == 2000
    assert better["model"]["counts"]["PENDING"] == 1
    assert better["baseline"]["counts"]["RESOLVED"] == 3
    assert better["baseline"]["metrics"]["n"] == 6
    worse = compare_ledger({"a": 0.2, "b": 0.5, "c": 0.3}).compare_to_baseline("m", "1")
    assert worse["comparison"]["mean_difference"] > 0


def test_compare_errors():
    led = compare_ledger({"a": 0.7, "b": 0.2, "c": 0.1})
    with pytest.raises(RacingShadowError):
        led.compare_to_baseline("m", "9")
    with pytest.raises(RacingShadowError):
        led.compare_to_baseline("m", "1", "other", "v")

    led = RacingShadowLedger()
    led.issue(rec("r1"))
    led.issue(mkt("r1"))
    with pytest.raises(RacingShadowError):
        led.compare_to_baseline("m", "1")

    cases = (
        dict(race="r2"),
        dict(cutoff=OFF - timedelta(hours=2)),
        dict(issued=OFF - timedelta(minutes=1)),
        dict(probs={"a": 0.5, "b": 0.5}),
    )
    for kw in cases:
        led = RacingShadowLedger()
        led.issue(rec("r1"))
        led.issue(mkt(**kw))
        led.resolve("r1", "RESOLVED", AFTER, "a")
        with pytest.raises(RacingShadowError):
            led.compare_to_baseline("m", "1")
