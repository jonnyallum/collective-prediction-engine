"""CPE-21 racing snapshot CSV ingestion and market baseline records (stdlib only, research only)."""
import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections.abc import Mapping

from .canonical import canonical_json, digest
from .racing import RacingError, devig_market
from .racing_shadow import RacingForecastRecord, RacingShadowError

HEADER = ["race_id", "off_time_utc", "cutoff_utc", "issued_at_utc", "race_code",
          "runner", "decimal_odds", "runner_status"]
RACE_CODES = ("Flat",)
STATUSES = ("DECLARED", "NON_RUNNER")
MIN_FIELD, MAX_FIELD = 5, 16
MIN_LEAD_MINUTES = 30
_NUMBER = re.compile(r"\d+(\.\d+)?([eE][+-]?\d+)?")


class RacingIngestError(ValueError):
    pass


@dataclass(frozen=True)
class SnapshotRunner:
    runner: str
    decimal_odds: float
    status: str


@dataclass(frozen=True)
class SnapshotRace:
    race_id: str
    off_time: datetime
    cutoff: datetime
    issued_at: datetime
    race_code: str
    runners: tuple
    lead_minutes: float


@dataclass(frozen=True)
class RacingSnapshot:
    source_id: str
    source_version: str
    provenance_digest: str
    data_digest: str
    races: tuple


def _text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise RacingIngestError(f"{what} must be a non-empty string")
    return value


def _time(value, what, line):
    if not (value.endswith("Z") or value.endswith("+00:00")):
        raise RacingIngestError(f"line {line}: {what} must be ISO-8601 UTC ending in Z or +00:00")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        raise RacingIngestError(f"line {line}: invalid {what} {value!r}") from None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise RacingIngestError(f"line {line}: {what} must be UTC-aware")
    return parsed


def _odds(value, line):
    if not _NUMBER.fullmatch(value):
        raise RacingIngestError(f"line {line}: invalid decimal_odds {value!r}")
    odds = float(value)
    if not math.isfinite(odds) or odds <= 1:
        raise RacingIngestError(f"line {line}: decimal_odds must be finite and > 1")
    return odds


def _provenance(provenance):
    if not isinstance(provenance, Mapping):
        raise RacingIngestError("provenance must be a mapping")
    source_id = _text(provenance.get("source_id"), "provenance source_id")
    source_version = _text(provenance.get("source_version"), "provenance source_version")
    try:
        canonical_json(provenance)
        return source_id, source_version, digest(provenance)
    except (TypeError, ValueError):
        raise RacingIngestError("provenance must be canonical-JSON serialisable") from None


def _rows(csv_bytes):
    if not isinstance(csv_bytes, bytes):
        raise RacingIngestError("csv_bytes must be bytes")
    if not csv_bytes.strip():
        raise RacingIngestError("empty CSV data")
    try:
        text = csv_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise RacingIngestError("CSV must be valid UTF-8") from None
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as e:
        raise RacingIngestError(f"malformed CSV: {e}") from None
    if not rows or rows[0] != HEADER:
        raise RacingIngestError(f"header must be exactly {','.join(HEADER)}")
    data = rows[1:]
    if not data:
        raise RacingIngestError("CSV has no data rows")
    for i, row in enumerate(data, start=2):
        if not any(cell.strip() for cell in row):
            raise RacingIngestError(f"line {i}: blank row")
        if len(row) != len(HEADER):
            raise RacingIngestError(f"line {i}: expected {len(HEADER)} columns, got {len(row)}")
    return data


def _build_race(race_id, rows):
    first = rows[0][1]
    for line, row in rows:
        if row[1:5] != first[1:5]:
            raise RacingIngestError(f"line {line}: race {race_id!r} rows disagree on times or race_code")
    line, row = rows[0]
    off = _time(row[1], "off_time_utc", line)
    cutoff = _time(row[2], "cutoff_utc", line)
    issued = _time(row[3], "issued_at_utc", line)
    if not cutoff <= issued <= off:
        raise RacingIngestError(f"race {race_id!r}: require cutoff <= issued_at <= off_time")
    if row[4] not in RACE_CODES:
        raise RacingIngestError(f"line {line}: race_code must be one of {RACE_CODES}")
    lead = (off - cutoff).total_seconds() / 60
    if lead < MIN_LEAD_MINUTES:
        raise RacingIngestError(f"race {race_id!r}: lead must be at least {MIN_LEAD_MINUTES} minutes")
    runners = {}
    for line, row in rows:
        name = _text(row[5], f"line {line}: runner")
        if name in runners:
            raise RacingIngestError(f"line {line}: duplicate runner {name!r} in race {race_id!r}")
        if row[7] not in STATUSES:
            raise RacingIngestError(f"line {line}: runner_status must be one of {STATUSES}")
        runners[name] = SnapshotRunner(name, _odds(row[6], line), row[7])
    declared = sum(1 for r in runners.values() if r.status == "DECLARED")
    if declared < 1:
        raise RacingIngestError(f"race {race_id!r}: no declared runners")
    if not MIN_FIELD <= declared <= MAX_FIELD:
        raise RacingIngestError(f"race {race_id!r}: declared field size must be {MIN_FIELD}..{MAX_FIELD}")
    return SnapshotRace(race_id, off, cutoff, issued, row[4],
                        tuple(runners[n] for n in sorted(runners)), lead)


def load_racing_snapshot(csv_bytes, provenance):
    source_id, source_version, provenance_digest = _provenance(provenance)
    data = _rows(csv_bytes)
    grouped = {}
    for line, row in enumerate(data, start=2):
        _text(row[0], f"line {line}: race_id")
        grouped.setdefault(row[0], []).append((line, row))
    races = sorted((_build_race(rid, rows) for rid, rows in grouped.items()),
                   key=lambda r: (r.off_time, r.race_id))
    return RacingSnapshot(source_id, source_version, provenance_digest,
                          hashlib.sha256(csv_bytes).hexdigest(), tuple(races))


def market_baseline_records(snapshot, model_label="market", model_version="devig-v1"):
    if not isinstance(snapshot, RacingSnapshot):
        raise RacingIngestError("snapshot must be a RacingSnapshot")
    _text(model_label, "model_label")
    _text(model_version, "model_version")
    records = []
    for race in snapshot.races:
        odds = {r.runner: r.decimal_odds for r in race.runners if r.status == "DECLARED"}
        try:
            records.append(RacingForecastRecord(
                race.race_id, race.off_time, race.cutoff, race.issued_at, devig_market(odds),
                model_label, model_version, snapshot.data_digest, snapshot.provenance_digest))
        except (RacingError, RacingShadowError) as e:
            raise RacingIngestError(f"race {race.race_id!r}: {e}") from None
    return tuple(records)
