"""Strict football CSV ingestion with a provenance manifest and exclusion gates (stdlib only)."""
import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .canonical import digest
from .football import Fixture, FootballError

CSV_COLUMNS = (
    "fixture_id", "kickoff_utc", "home_team", "away_team",
    "home_goals", "away_goals", "status", "source_record_id",
)
EXCLUSION_CODES = (
    "POSTPONED", "ABANDONED", "AWARDED", "FORFEITED", "MISSING_SCORE",
    "NON_UTC_KICKOFF", "DUPLICATE_FIXTURE", "CONFLICTING_DUPLICATE",
)
_STATUS_CODES = {
    "postponed": "POSTPONED", "abandoned": "ABANDONED",
    "awarded": "AWARDED", "forfeited": "FORFEITED",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class IngestError(ValueError):
    pass


def _text(v):
    return isinstance(v, str) and bool(v.strip())


@dataclass(frozen=True)
class SourceManifest:
    source_id: str
    title: str
    uri: str
    licence_name: str
    retrieved_at: datetime
    csv_sha256: str
    schema_version: str
    approved: bool
    licence_url: str = ""
    licence_evidence: str = ""
    row_count: int = None

    def __post_init__(self):
        for n in ("source_id", "title", "uri", "licence_name", "schema_version"):
            if not _text(getattr(self, n)):
                raise IngestError(f"{n} must be a non-empty string")
        for n in ("licence_url", "licence_evidence"):
            if not isinstance(getattr(self, n), str):
                raise IngestError(f"{n} must be a string")
        if not (self.licence_url.strip() or self.licence_evidence.strip()):
            raise IngestError("licence_url or licence_evidence is required")
        if not (isinstance(self.retrieved_at, datetime)
                and self.retrieved_at.utcoffset() == timedelta(0)):
            raise IngestError("retrieved_at must be a UTC-aware datetime")
        if not (isinstance(self.csv_sha256, str) and _SHA256.fullmatch(self.csv_sha256)):
            raise IngestError("csv_sha256 must be 64 lowercase hex characters")
        if not isinstance(self.approved, bool):
            raise IngestError("approved must be a bool")
        rc = self.row_count
        if rc is not None and (isinstance(rc, bool) or not isinstance(rc, int) or rc < 0):
            raise IngestError("row_count must be a non-negative int or None")


@dataclass(frozen=True)
class ExclusionRecord:
    row: int
    fixture_id: str
    source_record_id: str
    code: str


@dataclass(frozen=True)
class IngestResult:
    fixtures: tuple
    exclusions: tuple
    manifest_digest: str
    provenance_digest: str


def _parse_kickoff(value, row):
    """Return the UTC datetime, or None when the kickoff is naive or has a non-UTC offset."""
    try:
        dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        raise IngestError(f"row {row}: unparseable kickoff_utc {value!r}") from None
    if dt.utcoffset() != timedelta(0):
        return None
    return dt.astimezone(timezone.utc)


def _parse_goals(value, row):
    if value == "":
        return None
    if not (value.isascii() and value.isdigit()):
        raise IngestError(f"row {row}: goals must be non-negative integers, got {value!r}")
    return int(value)


def _read_rows(data):
    try:
        rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True))
    except (UnicodeDecodeError, csv.Error) as e:
        raise IngestError(f"malformed CSV: {e}") from None
    if not rows:
        raise IngestError("CSV has no header")
    header = rows[0]
    if len(set(header)) != len(header):
        raise IngestError("duplicate header columns")
    if set(header) != set(CSV_COLUMNS):
        missing, extra = set(CSV_COLUMNS) - set(header), set(header) - set(CSV_COLUMNS)
        raise IngestError(f"header mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    pos = {c: header.index(c) for c in CSV_COLUMNS}
    out = []
    for n, row in enumerate(rows[1:], 1):
        if len(row) != len(header):
            raise IngestError(f"row {n}: expected {len(header)} columns, got {len(row)}")
        out.append({c: row[pos[c]].strip() for c in CSV_COLUMNS})
    return out


def load_fixture_csv(data, manifest):
    if not isinstance(manifest, SourceManifest):
        raise IngestError("manifest must be a SourceManifest")
    if not isinstance(data, bytes):
        raise IngestError("data must be bytes")
    if not manifest.approved:
        raise IngestError("manifest is not approved")
    if hashlib.sha256(data).hexdigest() != manifest.csv_sha256:
        raise IngestError("csv_sha256 mismatch")
    rows = _read_rows(data)
    if manifest.row_count is not None and manifest.row_count != len(rows):
        raise IngestError(f"row_count mismatch: manifest {manifest.row_count}, csv {len(rows)}")

    exclusions, eligible = [], []
    for n, r in enumerate(rows, 1):
        for c in ("fixture_id", "home_team", "away_team", "status", "source_record_id"):
            if not r[c]:
                raise IngestError(f"row {n}: {c} is empty")
        status = r["status"]
        if status != "completed" and status not in _STATUS_CODES:
            raise IngestError(f"row {n}: unknown status {status!r}")

        def exclude(code, n=n, r=r):
            exclusions.append(ExclusionRecord(n, r["fixture_id"], r["source_record_id"], code))

        if status != "completed":
            exclude(_STATUS_CODES[status])
            continue
        kickoff = _parse_kickoff(r["kickoff_utc"], n)
        hg, ag = _parse_goals(r["home_goals"], n), _parse_goals(r["away_goals"], n)
        if kickoff is None:
            exclude("NON_UTC_KICKOFF")
        elif hg is None or ag is None:
            exclude("MISSING_SCORE")
        else:
            try:
                fx = Fixture(r["fixture_id"], kickoff, r["home_team"], r["away_team"], hg, ag)
            except FootballError as e:
                raise IngestError(f"row {n}: {e}") from None
            eligible.append((n, r, fx))

    groups = {}
    for item in eligible:
        groups.setdefault(item[1]["fixture_id"], []).append(item)
    fixtures = []
    for items in groups.values():
        conflict = any(i[1] != items[0][1] for i in items)
        for k, (n, r, fx) in enumerate(items):
            if conflict or k > 0:
                code = "CONFLICTING_DUPLICATE" if conflict else "DUPLICATE_FIXTURE"
                exclusions.append(ExclusionRecord(n, r["fixture_id"], r["source_record_id"], code))
            else:
                fixtures.append(fx)

    fixtures = tuple(sorted(fixtures, key=lambda f: (f.kickoff, f.fixture_id)))
    exclusions = tuple(sorted(exclusions, key=lambda e: e.row))
    manifest_digest = digest(manifest)
    provenance_digest = digest({
        "manifest_digest": manifest_digest,
        "csv_sha256": manifest.csv_sha256,
        "fixtures": fixtures,
        "exclusions": exclusions,
    })
    return IngestResult(fixtures, exclusions, manifest_digest, provenance_digest)
