"""Synthetic-only tests for strict CSV ingestion (no real data, no network)."""
import dataclasses
import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from cpe import (
    CSV_COLUMNS, EXCLUSION_CODES, ChronologicalSplit, FrequencyBaseline, IngestError,
    SourceManifest, load_fixture_csv, run_backtest,
)

T0 = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)


def row(fid="f1", ko="2024-01-01T12:00:00Z", h="A", a="B", hg="1", ag="0",
        st="completed", src=None):
    return [fid, ko, h, a, hg, ag, st, src or "src-" + fid]


def make(rows, header=CSV_COLUMNS, **kw):
    data = "\n".join(",".join(r) for r in [list(header), *rows]).encode() + b"\n"
    args = dict(
        source_id="synthetic", title="Synthetic fixtures", uri="synthetic://test",
        licence_name="CC0-1.0", licence_url="https://example.invalid/licence",
        retrieved_at=T0, csv_sha256=hashlib.sha256(data).hexdigest(),
        schema_version="1", approved=True,
    )
    args.update(kw)
    return data, SourceManifest(**args)


def load(rows, **kw):
    return load_fixture_csv(*make(rows, **kw))


def codes(res):
    return [e.code for e in res.exclusions]


def test_manifest_validation():
    _, m = make([row()])
    assert dataclasses.replace(m, licence_url="", licence_evidence="docs/licence.pdf")
    for bad in (
        dict(licence_name=" "), dict(title=""), dict(uri=""), dict(licence_url=""),
        dict(retrieved_at=T0.replace(tzinfo=None)),
        dict(retrieved_at=T0.astimezone(timezone(timedelta(hours=1)))),
        dict(csv_sha256="ABC"), dict(csv_sha256="A" * 64), dict(approved="yes"),
        dict(row_count=-1), dict(row_count=True), dict(schema_version=""),
    ):
        with pytest.raises(IngestError):
            dataclasses.replace(m, **bad)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.approved = False


def test_sha_mismatch_unapproved_and_row_count():
    data, m = make([row()])
    with pytest.raises(IngestError, match="sha256"):
        load_fixture_csv(data + b" ", m)
    with pytest.raises(IngestError, match="not approved"):
        load_fixture_csv(*make([row()], approved=False))
    with pytest.raises(IngestError, match="row_count"):
        load_fixture_csv(*make([row()], row_count=2))
    assert len(load([row()], row_count=1).fixtures) == 1
    with pytest.raises(IngestError):
        load_fixture_csv(bytearray(data), m)


@pytest.mark.parametrize("header", [
    CSV_COLUMNS[:-1],
    CSV_COLUMNS + ("extra",),
    CSV_COLUMNS[:-1] + ("fixture_id",),
    CSV_COLUMNS[:-1] + ("Source_Record_Id",),
])
def test_bad_headers(header):
    with pytest.raises(IngestError, match="header"):
        load([row()[:len(header)]], header=header)


@pytest.mark.parametrize("bad", [
    row()[:-1],
    row() + ["x"],
    [],
    row(fid=""),
    row(h=""),
    row(src=""),
    row(st="Completed"),
    row(ko="not-a-date"),
    row(hg="-1"),
    row(hg="1.5"),
    row(hg="x"),
    row(h="A", a="A"),
])
def test_malformed_rows(bad):
    with pytest.raises(IngestError):
        load([row("ok"), bad])


def test_unterminated_quote_and_bad_utf8():
    for data in (b",".join(c.encode() for c in CSV_COLUMNS) + b'\n"x,1\n', b"\xff\xfe"):
        m = make([row()])[1]
        m = dataclasses.replace(m, csv_sha256=hashlib.sha256(data).hexdigest())
        with pytest.raises(IngestError):
            load_fixture_csv(data, m)


def test_valid_fixtures_sorted_and_immutable():
    res = load([
        row("b", "2024-01-03T12:00:00Z"), row("z", "2024-01-02T12:00:00+00:00"),
        row("a", "2024-01-02T12:00:00Z", h="C", a="D", hg="2", ag="2"),
    ])
    assert [f.fixture_id for f in res.fixtures] == ["a", "z", "b"]
    assert res.fixtures[0].kickoff.utcoffset() == timedelta(0)
    assert res.exclusions == ()
    assert isinstance(res.fixtures, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.fixtures = ()


def test_every_exclusion_code():
    res = load([
        row("p", st="postponed", hg="", ag="", ko=""),
        row("ab", st="abandoned"),
        row("aw", st="awarded", hg="3", ag="0"),
        row("fo", st="forfeited"),
        row("ms", hg="", ag=""),
        row("ms2", ag=""),
        row("nu", ko="2024-01-01T12:00:00+01:00"),
        row("nn", ko="2024-01-01T12:00:00"),
        row("d"), row("d"),
        row("c"), row("c", hg="2"),
        row("ok"),
    ])
    assert codes(res) == [
        "POSTPONED", "ABANDONED", "AWARDED", "FORFEITED", "MISSING_SCORE", "MISSING_SCORE",
        "NON_UTC_KICKOFF", "NON_UTC_KICKOFF", "DUPLICATE_FIXTURE",
        "CONFLICTING_DUPLICATE", "CONFLICTING_DUPLICATE",
    ]
    assert set(codes(res)) == set(EXCLUSION_CODES)
    assert [f.fixture_id for f in res.fixtures] == ["d", "ok"]
    assert [e.row for e in res.exclusions] == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]
    assert res.exclusions[0].source_record_id == "src-p"


def test_duplicate_and_conflict_details():
    res = load([row("d"), row("d"), row("d"), row("c", src="s1"), row("c", src="s2")])
    assert codes(res) == ["DUPLICATE_FIXTURE"] * 2 + ["CONFLICTING_DUPLICATE"] * 2
    assert [f.fixture_id for f in res.fixtures] == ["d"]
    # a conflict excludes every copy, even one repeated identically
    res = load([row("c"), row("c"), row("c", ag="5")])
    assert res.fixtures == () and codes(res) == ["CONFLICTING_DUPLICATE"] * 3


def test_status_exclusion_precedes_kickoff_and_score_checks():
    res = load([row("x", st="postponed", ko="2024-01-01T12:00:00+05:00", hg="", ag="")])
    assert codes(res) == ["POSTPONED"]


def test_digest_deterministic_and_sensitive():
    rows = [row("a"), row("b", "2024-01-02T12:00:00Z"), row("p", st="postponed")]
    r1, r2 = load(rows), load(rows)
    assert r1 == r2 and len(r1.provenance_digest) == 64
    assert r1.provenance_digest != r1.manifest_digest
    assert load(rows, title="Other").provenance_digest != r1.provenance_digest
    assert load(rows[:2]).provenance_digest != r1.provenance_digest
    assert load(rows[::-1]).manifest_digest != r1.manifest_digest  # sha differs


def test_loaded_fixtures_feed_backtest():
    rows = [
        row(f"f{i}", (T0 + timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            hg=str(i % 3), ag=str(i % 2))
        for i in range(12)
    ] + [row("pp", st="postponed")]
    res = load(rows)
    assert len(res.fixtures) == 12
    split = ChronologicalSplit.from_fixtures(
        res.fixtures, T0 + timedelta(days=6), T0 + timedelta(days=9))
    reports = run_backtest(split, {"frequency": FrequencyBaseline()})
    assert set(reports) == {"frequency"}
