# CPE-02c Strict Football CSV Ingestion

Status: **no real licensed dataset has been verified or loaded.** `cpe/ingest.py` is exercised only by
synthetic data in `tests/test_ingest.py`; no network or external data is used. Nothing here
grants or implies a licence to any real source.

## CSV schema
UTF-8 with a header row containing exactly these columns (any order, none missing, extra or duplicated):
`fixture_id, kickoff_utc, home_team, away_team, home_goals, away_goals, status, source_record_id`.

- Every data row must have the same column count as the header; blank lines, bad quoting and invalid UTF-8 raise `IngestError`.
- Values are whitespace-stripped. `fixture_id`, `home_team`, `away_team`, `status` and `source_record_id` must be non-empty.
- `status` is exactly one of `completed`, `postponed`, `abandoned`, `awarded`, `forfeited` (case-sensitive); anything else raises.
- Only `completed` is normal play. For other statuses `kickoff_utc` and goals are not read.
- For `completed` rows `kickoff_utc` must be ISO-8601 (unparseable raises); goals are ASCII digits or empty (anything else raises).

## Manifest and licensing checklist
`SourceManifest` is frozen. `load_fixture_csv` refuses a manifest unless all of these hold:
- [ ] `source_id`, `title`, `uri`, `licence_name`, `schema_version` non-empty.
- [ ] `licence_url` or `licence_evidence` (reference to stored licence text or written permission) non-empty.
- [ ] `retrieved_at` is a UTC-aware datetime.
- [ ] `csv_sha256` is 64 lowercase hex characters and equals the SHA-256 of the exact bytes supplied (checked before any parsing).
- [ ] `row_count`, if given, equals the number of data rows.
- [ ] `approved is True`. A human must set this only after confirming the licence permits this use.

## Exclusion rules and order
Rows are evaluated in CSV order; the first matching rule applies. Excluded rows never become fixtures.
1. `status` postponed / abandoned / awarded / forfeited -> `POSTPONED` / `ABANDONED` / `AWARDED` / `FORFEITED`.
2. `completed` with a kickoff that has no offset or a non-zero offset -> `NON_UTC_KICKOFF` (`Z` and `+00:00` are UTC; no conversion is guessed).
3. `completed` with either goal empty -> `MISSING_SCORE`.
4. Among the remaining rows, grouped by `fixture_id`: if every row is identical in all eight columns, the first is kept and later ones are `DUPLICATE_FIXTURE`; if any differ (including `source_record_id`), all rows for that ID are `CONFLICTING_DUPLICATE`.

An ID that appears in an earlier-excluded row (rules 1-3) and again as an eligible row is not treated as a duplicate.
Each `ExclusionRecord` holds the 1-based data-row number, `fixture_id`, `source_record_id` and `code`, ordered by row.
Kept `Fixture`s are sorted by `(kickoff, fixture_id)`.

## Deterministic digests
Digests use `cpe.canonical.digest` (SHA-256 of canonical JSON: sorted keys, compact separators, UTC `Z` datetimes).
- `manifest_digest = digest(manifest)` (all manifest fields).
- `provenance_digest = digest({"manifest_digest", "csv_sha256", "fixtures", "exclusions"})` using the sorted fixtures and exclusions above.

The same bytes and manifest always give the same digests; changing any manifest field, the CSV or the set of kept/excluded rows changes `provenance_digest`.
