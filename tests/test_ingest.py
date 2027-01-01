import hashlib
import sys
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpe import (  # noqa: E402
    EXCLUSION_CODES, ChronologicalSplit, FrequencyBaseline, IngestError,
    SourceManifest, load_fixture_csv, run_backtest,
)

HDR = "fixture_id,kickoff_utc,home_team,away_team,home_goals,away_goals,status,source_record_id"
T = "2026-01-%02dT12:00:00Z"


def row(fid, day=1, hg="1", ag="0", status="completed", src=None, ko=None, home="A", away="B"):
    return f"{fid},{ko or T % day},{home},{away},{hg},{ag},{status},{src or 's' + fid}"


def csv_bytes(*rows, header=HDR):
    return "\n".join([header, *rows]).encode() + b"\n"


def manifest(data, **kw):
    base = dict(source_id="synthetic", title="Synthetic fixtures", uri="synthetic://test",
                licence_name="CC0-1.0", licence_url="https://example.invalid/licence",
                retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                csv_sha256=hashlib.sha256(data).hexdigest(), approved=True)
    base.update(kw)
    return SourceManifest(**base)


def load(*rows, header=HDR, **kw):
    data = csv_bytes(*rows, header=header)
    return load_fixture_csv(data, manifest(data, **kw))


def test_manifest_validation():
    data = b"x"
    m = manifest(data)
    with pytest.raises(FrozenInstanceError):
        m.title = "other"
    for bad in ({"licence_name": " "}, {"licence_url": ""}, {"uri": ""}, {"source_id": ""},
                {"csv_sha256": "AB" * 32}, {"row_count": -1}, {"row_count": True},
                {"schema_version": "v0"}, {"approved": "yes"},
                {"retrieved_at": datetime(2026, 1, 1)}):
        with pytest.raises(IngestError):
            manifest(data, **bad)
    with pytest.raises(IngestError, match="not approved"):
        load_fixture_csv(data, manifest(data, approved=False))


def test_sha_mismatch_and_row_count():
    data = csv_bytes(row("1"))
    with pytest.raises(IngestError, match="sha256"):
        load_fixture_csv(data + b" ", manifest(data))
    with pytest.raises(IngestError, match="row_count"):
        load_fixture_csv(data, manifest(data, row_count=2))
    assert load_fixture_csv(data, manifest(data, row_count=1)).fixtures


@pytest.mark.parametrize("header", [
    HDR.rsplit(",", 1)[0],
    HDR + ",extra",
    HDR.replace("status", "home_team"),
    HDR.replace("status", "Status"),
])
def test_bad_headers(header):
    with pytest.raises(IngestError, match="headers"):
        load(row("1"), header=header)


@pytest.mark.parametrize("bad", [
    "1,2026-01-01T12:00:00Z,A,B,1,0,completed",
    "1,2026-01-01T12:00:00Z,A,B,1,0,completed,s1,x",
    row("1", src=" "),
    row("", src="s"),
    row("1", home=" "),
    row("1", away="A"),
    row("1", status="Completed"),
    row("1", status="live"),
    row("1", hg="1.0"),
    row("1", hg="-1"),
    row("1", hg="True"),
    row("1", ag="two"),
    row("1", ko="yesterday"),
    "",
])
def test_bad_rows(bad):
    with pytest.raises(IngestError):
        load(row("0"), bad)


def test_invalid_bytes_and_empty():
    for data in (b"\xff\xfe", b""):
        with pytest.raises(IngestError):
            load_fixture_csv(data, manifest(data))


def test_valid_fixtures_sorted_and_immutable():
    res = load(row("b", 3), row("a", 3), row("c", 1, hg="2", ag="2"), row("d", 2))
    assert [f.fixture_id for f in res.fixtures] == ["c", "d", "a", "b"]
    assert res.fixtures[0].home_goals == 2 and not res.exclusions
    assert res.source_records[0] == ("c", "sc")
    with pytest.raises(FrozenInstanceError):
        res.fixtures = ()


def test_every_exclusion_code():
    res = load(
        row("p", status="postponed", hg="", ag=""), row("ab", status="abandoned", hg="1"),
        row("aw", status="awarded", hg="3", ag="0"), row("fo", status="forfeited"),
        row("ms", hg="", ag=""), row("ms2", ag=""),
        row("nu", ko="2026-01-05T12:00:00+01:00"), row("nv", ko="2026-01-05T12:00:00"),
        row("dup"), row("dup"),
        row("cf", hg="1"), row("cf", hg="2"),
        row("ok", 2),
    )
    got = {(e.fixture_id, e.code) for e in res.exclusions}
    assert got == {("p", "POSTPONED"), ("ab", "ABANDONED"), ("aw", "AWARDED"),
                   ("fo", "FORFEITED"), ("ms", "MISSING_SCORE"), ("ms2", "MISSING_SCORE"),
                   ("nu", "NON_UTC_KICKOFF"), ("nv", "NON_UTC_KICKOFF"),
                   ("dup", "DUPLICATE_FIXTURE"), ("cf", "CONFLICTING_DUPLICATE")}
    assert {e.code for e in res.exclusions} == set(EXCLUSION_CODES)
    assert [f.fixture_id for f in res.fixtures] == ["dup", "ok"]
    assert sum(e.code == "CONFLICTING_DUPLICATE" for e in res.exclusions) == 2
    assert [e.line for e in res.exclusions] == sorted(e.line for e in res.exclusions)


def test_conflict_excludes_all_including_third_identical_copy():
    res = load(row("x"), row("x"), row("x", hg="5"))
    assert not res.fixtures
    assert [e.code for e in res.exclusions] == ["CONFLICTING_DUPLICATE"] * 3


def test_provenance_digest_deterministic_and_sensitive():
    a = load(row("1"), row("2", 2))
    assert a.provenance_digest == load(row("1"), row("2", 2)).provenance_digest
    assert a.provenance_digest != load(row("1"), row("2", 2, src="other")).provenance_digest
    assert a.provenance_digest != load(row("1"), row("2", 2), title="Other").provenance_digest
    assert a.manifest_digest != load(row("1"), row("2", 2), title="Other").manifest_digest
    assert len(a.provenance_digest) == 64


def test_loaded_fixtures_feed_backtest():
    rows = [row(str(i), i, hg=str(i % 3), ag="1") for i in range(1, 9)]
    res = load(*rows, row("pp", 9, status="postponed", hg="", ag=""))
    split = ChronologicalSplit.from_fixtures(
        res.fixtures, datetime(2026, 1, 5, tzinfo=timezone.utc),
        datetime(2026, 1, 6, tzinfo=timezone.utc))
    reports = run_backtest(split, {"freq": FrequencyBaseline()})
    assert "freq" in reports and len(split.test) == 3
