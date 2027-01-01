# CPE-02c: Football CSV ingestion

**Status: no real licensed dataset has been verified or loaded.** Only synthetic
test fixtures exist. Code in `cpe/ingest.py` is stdlib-only and performs no network access.

## CSV schema (`cpe-football-csv/1`)

UTF-8 CSV. Headers must be exactly these eight columns (any order; no missing, extra
or duplicate headers):

`fixture_id, kickoff_utc, home_team, away_team, home_goals, away_goals, status, source_record_id`

- `fixture_id`, `home_team`, `away_team`, `source_record_id`: non-empty after trimming; teams differ.
- `kickoff_utc`: ISO-8601 datetime. Unparseable values reject the file.
- `home_goals`, `away_goals`: empty, or ASCII digits only (no signs, decimals or text).
- `status`: exactly lowercase `completed`, `postponed`, `abandoned`, `awarded`, `forfeited`.
- Wrong field count, blank lines, bad UTF-8 or any malformed value raise `IngestError`
  (the whole file is rejected; nothing is silently repaired).

## Manifest and licensing checklist

`SourceManifest` is frozen. Before setting `approved=True`, confirm and record:

- [ ] `source_id`, `title`, `uri` (source URI or name) are non-empty.
- [ ] `licence_name` and `licence_url` (URL or evidence reference) are non-empty and the
      licence permits this use and redistribution of derived results.
- [ ] `retrieved_at` is the UTC time the file was obtained.
- [ ] `csv_sha256` is the lowercase SHA-256 of the exact bytes; checked before parsing.
- [ ] `row_count` (optional) equals the number of data rows.
- [ ] `schema_version` is `cpe-football-csv/1`; a human reviewer has set `approved`.

`load_fixture_csv(data, manifest)` refuses unapproved manifests and hash mismatches.

## Exclusion rules

Only `status=completed` normal-play rows with a UTC kickoff and both scores become
`Fixture`s. Other valid rows are returned as `ExclusionRecord(line, fixture_id,
source_record_id, code)` in file order, first matching code wins:

| Code | Rule |
|---|---|
| `CONFLICTING_DUPLICATE` | same `fixture_id` with differing rows: all copies excluded |
| `DUPLICATE_FIXTURE` | identical repeat of an earlier row; the first copy is kept |
| `POSTPONED`, `ABANDONED`, `AWARDED`, `FORFEITED` | from `status` |
| `NON_UTC_KICKOFF` | kickoff is naive or has a non-zero offset |
| `MISSING_SCORE` | completed row with an empty goal field |

Fixtures are sorted by `(kickoff, fixture_id)`.

## Digests

- `manifest_digest` = `cpe.canonical.digest(manifest)` (SHA-256 of canonical JSON).
- `provenance_digest` = `digest({manifest_digest, fixtures, source_records, exclusions})`,
  where `source_records` is the `(fixture_id, source_record_id)` list aligned with `fixtures`.
  Identical bytes and manifest give identical digests.
