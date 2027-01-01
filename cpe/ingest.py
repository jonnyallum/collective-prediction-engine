"""Strict football CSV ingestion with provenance manifest and exclusion gates (stdlib only)."""
import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .canonical import digest
from .football import Fixture

SCHEMA_VERSION = "cpe-football-csv/1"
COLUMNS = ("fixture_id", "kickoff_utc", "home_team", "away_team",
           "home_goals", "away_goals", "status", "source_record_id")
STATUS_EXCLUSIONS = {"postponed": "POSTPONED", "abandoned": "ABANDONED",
                     "awarded": "AWARDED", "forfeited": "FORFEITED"}
STATUSES = frozenset(("completed", *STATUS_EXCLUSIONS))
EXCLUSION_CODES = (*STATUS_EXCLUSIONS.values(), "MISSING_SCORE", "NON_UTC_KICKOFF",
                   "DUPLICATE_FIXTURE", "CONFLICTING_DUPLICATE")
_SHA = re.compile(r"[0-9a-f]{64}")
_INT = re.compile(r"[0-9]+")


class IngestError(ValueError):
    pass


def _text(v):
    return isinstance(v, str) and bool(v.strip())


@dataclass(frozen=True)
class SourceManifest:
    source_id: str
    title: str
    uri: str  # source URI or name
    licence_name: str
    licence_url: str  # licence URL or evidence reference
    retrieved_at: datetime
    csv_sha256: str
    schema_version: str = SCHEMA_VERSION
    approved: bool = False
    row_count: int = None

    def __post_init__(self):
        for n in ("source_id", "title", "uri", "licence_name", "licence_url"):
            if not _text(getattr(self, n)):
                raise IngestError(f"{n} must be a non-empty string")
        if not (isinstance(self.retrieved_at, datetime)
                and self.retrieved_at.utcoffset() == timedelta(0)):
            raise IngestError("retrieved_at must be a UTC-aware datetime")
        if not (isinstance(self.csv_sha256, str) and _SHA.fullmatch(self.csv_sha256)):
            raise IngestError("csv_sha256 must be 64 lowercase hex characters")
        if self.schema_version != SCHEMA_VERSION:
            raise IngestError(f"schema_version must be {SCHEMA_VERSION}")
        if not isinstance(self.approved, bool):
            raise IngestError("approved must be a bool")
        if self.row_count is not None and (
                not isinstance(self.row_count, int) or isinstance(self.row_count, bool)
                or self.row_count < 0):
            raise IngestError("row_count must be None or a non-negative int")


@dataclass(frozen=True)
class ExclusionRecord:
    line: int
    fixture_id: str
    source_record_id: str
    code: str


@dataclass(frozen=True)
class IngestResult:
    fixtures: tuple
    source_records: tuple  # ((fixture_id, source_record_id), ...) aligned with fixtures
    exclusions: tuple
    manifest_digest: str
    provenance_digest: str


def _kickoff(v, line):
    try:
        dt = datetime.fromisoformat(v[:-1] + "+00:00" if v.endswith("Z") else v)
    except ValueError:
        raise IngestError(f"line {line}: malformed kickoff_utc") from None
    return dt, dt.utcoffset() == timedelta(0)


def _goals(v, line):
    if v == "":
        return None
    if not _INT.fullmatch(v):
        raise IngestError(f"line {line}: goals must be non-negative integers")
    return int(v)


def _parse_rows(text):
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise IngestError("empty CSV") from None
    except csv.Error as e:
        raise IngestError(f"malformed CSV: {e}") from None
    if len(set(header)) != len(header) or set(header) != set(COLUMNS):
        raise IngestError("CSV headers must be exactly " + ",".join(COLUMNS))
    idx = [header.index(c) for c in COLUMNS]
    rows = []
    try:
        for raw in reader:
            line = reader.line_num
            if len(raw) != len(header):
                raise IngestError(f"line {line}: expected {len(header)} fields, got {len(raw)}")
            fid, ko, home, away, hg, ag, status, src = (raw[i].strip() for i in idx)
            for n, v in (("fixture_id", fid), ("home_team", home),
                         ("away_team", away), ("source_record_id", src)):
                if not v:
                    raise IngestError(f"line {line}: {n} must be non-empty")
            if home == away:
                raise IngestError(f"line {line}: teams must differ")
            if status not in STATUSES:
                raise IngestError(f"line {line}: unknown status {status!r}")
            kickoff, is_utc = _kickoff(ko, line)
            rows.append({"line": line, "key": (fid, ko, home, away, hg, ag, status, src),
                         "fid": fid, "src": src, "status": status, "kickoff": kickoff,
                         "utc": is_utc, "home": home, "away": away,
                         "hg": _goals(hg, line), "ag": _goals(ag, line)})
    except csv.Error as e:
        raise IngestError(f"malformed CSV: {e}") from None
    return rows


def _row_exclusion(r):
    if r["status"] != "completed":
        return STATUS_EXCLUSIONS[r["status"]]
    if not r["utc"]:
        return "NON_UTC_KICKOFF"
    if r["hg"] is None or r["ag"] is None:
        return "MISSING_SCORE"
    return None


def load_fixture_csv(data, manifest):
    if not isinstance(manifest, SourceManifest):
        raise IngestError("manifest must be a SourceManifest")
    if not manifest.approved:
        raise IngestError("manifest is not approved")
    if not isinstance(data, (bytes, bytearray)):
        raise IngestError("data must be bytes")
    if hashlib.sha256(data).hexdigest() != manifest.csv_sha256:
        raise IngestError("csv_sha256 mismatch")
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError:
        raise IngestError("CSV must be UTF-8") from None
    rows = _parse_rows(text)
    if manifest.row_count is not None and manifest.row_count != len(rows):
        raise IngestError("row_count mismatch")

    groups = {}
    for r in rows:
        groups.setdefault(r["fid"], []).append(r)
    codes = {}
    for g in groups.values():
        if len({r["key"] for r in g}) > 1:
            for r in g:
                codes[r["line"]] = "CONFLICTING_DUPLICATE"
        else:
            for r in g[1:]:
                codes[r["line"]] = "DUPLICATE_FIXTURE"

    kept, exclusions = [], []
    for r in rows:
        code = codes.get(r["line"]) or _row_exclusion(r)
        if code:
            exclusions.append(ExclusionRecord(r["line"], r["fid"], r["src"], code))
        else:
            kept.append(r)
    kept.sort(key=lambda r: (r["kickoff"], r["fid"]))
    fixtures = tuple(Fixture(r["fid"], r["kickoff"], r["home"], r["away"], r["hg"], r["ag"])
                     for r in kept)
    sources = tuple((r["fid"], r["src"]) for r in kept)
    exclusions = tuple(exclusions)
    manifest_digest = digest(manifest)
    provenance_digest = digest({"manifest_digest": manifest_digest, "fixtures": fixtures,
                                "source_records": sources, "exclusions": exclusions})
    return IngestResult(fixtures, sources, exclusions, manifest_digest, provenance_digest)
