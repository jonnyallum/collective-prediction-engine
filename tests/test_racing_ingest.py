import hashlib
import math
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from cpe import (RacingIngestError, RacingSnapshot, SnapshotRace, digest,
                 load_racing_snapshot, market_baseline_records)

HEADER = "race_id,off_time_utc,cutoff_utc,issued_at_utc,race_code,runner,decimal_odds,runner_status"
PROV = {"source_id": "fixture", "source_version": "1"}
OFF = "2027-02-01T15:00:00Z"
CUT = "2027-02-01T14:00:00Z"
ISS = "2027-02-01T14:10:00+00:00"


def race(rid="r1", off=OFF, cut=CUT, iss=ISS, code="Flat", n=5, odds=None, extra=()):
    rows = [(rid, off, cut, iss, code, f"h{i}", (odds or {}).get(i, 2.0 + i), "DECLARED")
            for i in range(n)]
    rows += [(rid, off, cut, iss, code, name, o, s) for name, o, s in extra]
    return rows


def csv_of(rows, header=HEADER):
    lines = [header] + [",".join(str(c) for c in r) for r in rows]
    return ("\n".join(lines) + "\n").encode()


def load(rows=None, **kw):
    return load_racing_snapshot(csv_of(race() if rows is None else rows, **kw), PROV)


def bad(data, prov=PROV, match=None):
    with pytest.raises(RacingIngestError, match=match):
        load_racing_snapshot(data, prov)


def test_header_and_bytes_errors():
    bad(csv_of(race(), header=HEADER.replace("runner,", "horse,")), match="header")
    bad(csv_of(race(), header=HEADER + ",extra"), match="header")
    bad(csv_of(race(), header=HEADER.rsplit(",", 1)[0]), match="header")
    bad(csv_of(race(), header=HEADER + ",race_id"), match="header")
    bad(csv_of(race()).decode(), match="bytes")
    bad(b"", match="empty")
    bad(b"  \n", match="empty")
    bad((HEADER + "\n").encode(), match="no data")
    bad(csv_of(race()) + b"\xff\xfe", match="UTF-8")


def test_blank_and_column_count_errors():
    good = csv_of(race()).decode()
    bad((good + "\n").encode(), match="blank")
    bad((good + " , , , , , , , \n").encode(), match="blank")
    bad((good + "r1,a,b\n").encode(), match="columns")
    bad((good.rstrip("\n") + ",x\n").encode(), match="columns")


def test_ids_and_runner_non_empty():
    rows = race()
    bad(csv_of([("",) + rows[0][1:]] + rows[1:]), match="race_id")
    bad(csv_of([rows[0][:5] + (" ",) + rows[0][6:]] + rows[1:]), match="runner")


@pytest.mark.parametrize("off,cut,iss", [
    ("2027-02-01T15:00:00", CUT, ISS),
    (OFF, CUT, "2027-02-01T14:10:00+01:00"),
    ("nonsense", CUT, ISS),
    (OFF, CUT, "2027-02-01T15:00:01Z"),
    (OFF, CUT, "2027-02-01T13:59:59Z"),
    (OFF, "2027-02-01T14:30:01Z", "2027-02-01T14:45:00Z"),
])
def test_time_errors(off, cut, iss):
    bad(csv_of(race(off=off, cut=cut, iss=iss)))


def test_race_code_status_errors():
    bad(csv_of(race(code="Hurdle")), match="race_code")
    bad(csv_of(race(extra=[("x", 3.0, "WITHDRAWN")])), match="runner_status")


@pytest.mark.parametrize("odds", ["1", "1.0", "0.5", "-2", "nan", "inf", "1e999", "abc", "", "1_0", " 3"])
def test_odds_errors(odds):
    bad(csv_of(race(odds={0: odds})))


def test_non_runner_odds_also_validated():
    bad(csv_of(race(extra=[("nr", 1.0, "NON_RUNNER")])), match="decimal_odds")


def test_duplicate_runner_and_inconsistent_race():
    bad(csv_of(race(extra=[("h0", 9.0, "NON_RUNNER")])), match="duplicate")
    rows = race()
    rows[1] = rows[1][:2] + ("2027-02-01T13:00:00Z",) + rows[1][3:]
    bad(csv_of(rows), match="disagree")
    rows = race()
    rows[1] = rows[1][:4] + ("Other",) + rows[1][5:]
    bad(csv_of(rows), match="disagree")


def test_field_size_errors():
    bad(csv_of(race(n=4, extra=[("nr", 5.0, "NON_RUNNER")])), match="field size")
    bad(csv_of(race(n=17)), match="field size")
    assert len(load(race(n=16)).races[0].runners) == 16
    bad(csv_of([("r1", OFF, CUT, ISS, "Flat", "nr", 5.0, "NON_RUNNER")]), match="declared")


def test_lead_time_errors_and_value():
    bad(csv_of(race(cut="2027-02-01T14:30:01Z", iss="2027-02-01T14:40:00Z")), match="lead")
    snap = load(race(cut="2027-02-01T14:30:00Z", iss="2027-02-01T14:30:00Z"))
    assert snap.races[0].lead_minutes == 30
    assert load().races[0].lead_minutes == 60


@pytest.mark.parametrize("prov", [
    None, [], {}, {"source_id": "a"}, {"source_version": "1"},
    {"source_id": "", "source_version": "1"}, {"source_id": "a", "source_version": " "},
    {"source_id": 1, "source_version": "1"},
    {"source_id": "a", "source_version": "1", "bad": object()},
    {"source_id": "a", "source_version": "1", "bad": float("nan")},
])
def test_provenance_errors(prov):
    bad(csv_of(race()), prov)


def test_sorting_immutability_and_digests():
    rows = (race("b", off="2027-02-01T16:00:00Z", cut="2027-02-01T15:00:00Z", iss="2027-02-01T15:10:00Z")
            + race("z") + race("a"))
    rows[0], rows[1] = rows[1], rows[0]
    data = csv_of(rows)
    snap = load_racing_snapshot(data, PROV)
    assert [r.race_id for r in snap.races] == ["a", "z", "b"]
    assert snap.races[0].off_time == datetime(2027, 2, 1, 15, tzinfo=timezone.utc)
    names = [r.runner for r in snap.races[0].runners]
    assert names == sorted(names)
    assert snap.data_digest == hashlib.sha256(data).hexdigest()
    assert snap.provenance_digest == digest(PROV)
    assert (snap.source_id, snap.source_version) == ("fixture", "1")
    assert isinstance(snap.races, tuple) and isinstance(snap.races[0].runners, tuple)
    with pytest.raises(FrozenInstanceError):
        snap.data_digest = "x"
    with pytest.raises(FrozenInstanceError):
        snap.races[0].runners[0].decimal_odds = 9.0
    assert load_racing_snapshot(data, PROV) == snap


def test_baseline_declared_only_devig():
    snap = load(race(extra=[("nr", 1.5, "NON_RUNNER")]))
    (rec,) = market_baseline_records(snap)
    assert "nr" not in rec.probabilities and len(rec.probabilities) == 5
    assert math.isclose(math.fsum(rec.probabilities.values()), 1.0)
    inv = {f"h{i}": 1 / (2.0 + i) for i in range(5)}
    total = sum(inv.values())
    for name, v in inv.items():
        assert math.isclose(rec.probabilities[name], v / total)
    race0 = snap.races[0]
    assert (rec.race_id, rec.off_time, rec.cutoff, rec.issued_at) == (
        "r1", race0.off_time, race0.cutoff, race0.issued_at)
    assert (rec.model_label, rec.model_version) == ("market", "devig-v1")
    assert rec.data_digest == snap.data_digest and rec.provenance_digest == snap.provenance_digest
    assert len(rec.digest) == 64


def test_baseline_order_labels_and_errors():
    rows = race("b", off="2027-02-01T16:00:00Z", cut="2027-02-01T15:00:00Z", iss="2027-02-01T15:00:00Z") + race("a")
    snap = load(rows)
    recs = market_baseline_records(snap, "m2", "v2")
    assert [r.race_id for r in recs] == ["a", "b"]
    assert {(r.model_label, r.model_version) for r in recs} == {("m2", "v2")}
    assert recs == market_baseline_records(snap, "m2", "v2")
    with pytest.raises(RacingIngestError):
        market_baseline_records(object())
    with pytest.raises(RacingIngestError):
        market_baseline_records(snap, model_label="")
    with pytest.raises(RacingIngestError):
        market_baseline_records(snap, model_version=" ")
    r0 = snap.races[0]
    broken = RacingSnapshot("s", "1", "pd", "dd", (
        SnapshotRace("r", r0.off_time, r0.cutoff, r0.issued_at, "Flat", (), 60.0),))
    with pytest.raises(RacingIngestError):
        market_baseline_records(broken)
