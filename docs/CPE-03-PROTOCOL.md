# CPE-03 Football Qualification Protocol (frozen before scoring)

Status: frozen 2027-01-01 ~16:26 UTC, before running any model evaluation on this dataset.

## Pinned dataset
- Source: `openfootball/football.json` at commit `968ca0175b30f684414ef1e71b8aafd840823fc4`.
- Licence: CC0 1.0 Universal (public domain dedication); source `LICENSE.md` copied beside the CSV.
- Scope: English Premier League, 15 complete seasons 2010/11 through 2024/25 only.
- Rows: 5,700 completed fixtures (380 per season). Incomplete 2025/26 and 2026/27 seasons and all other leagues are out of scope.
- Derived CSV: `data/raw/openfootball_epl_2010_2025.csv`; SHA-256 `c2cff1df51e81a8dc61fda0792ccc7a8d4d56add4a21b3aa75a4f61ec934e003`.
- Manifest: `data/raw/openfootball_epl_2010_2025.manifest.json` (`cpe-football-csv/1`, approved, 5,700 rows).
- Transformation: local UK date/time converted to UTC via `Europe/London`; full-time score only; deterministic fixture IDs `OF-<season>-<index>`.
- The generated manifest pins every source season file's SHA-256.

## Frozen split (UTC kickoff boundaries)
- **Train:** `kickoff < 2020-07-01T00:00:00Z` — seasons 2010/11 through 2019/20; expected 3,800 fixtures.
- **Validation:** `2020-07-01T00:00:00Z <= kickoff < 2023-07-01T00:00:00Z` — seasons 2020/21 through 2022/23; expected 1,140 fixtures.
- **Test:** `kickoff >= 2023-07-01T00:00:00Z` — seasons 2023/24 and 2024/25; expected 760 fixtures.
- No shuffling, no overlap, no refitting on validation/test. Models fit on train only; no hyperparameter tuning after observing test.

## Frozen models and parameters
- `FrequencyBaseline(smoothing=1.0)` — smoothed empirical 1X2 rates.
- `EloModel(initial_rating=1500.0, home_advantage=65.0, k_factor=20.0, draw_base=0.28)` — chronological updates on train only.
- `PoissonModel(smoothing=1.0, max_iter=200, tol=1e-9)` with `max_goals=10` — team attack/defence/home advantage fit on train only; truncated score matrix probabilities renormalised by `predict`.

All target resolution is full-time 90 minutes plus stoppage (home/draw/away). No odds, betting or external features are used.

## Metrics and acceptance (from `docs/CPE-02-PREREG.md`)
- Report n, multiclass Brier, log loss, accuracy, top-label 10-bin reliability, and ECE on validation and test.
- Challenger acceptance requires **both** lower Brier and lower log loss than `FrequencyBaseline` on test, with a paired bootstrap 95% confidence interval (2,000 resamples over test fixtures, deterministic seed) of the Brier difference excluding zero.
- Calibration acceptance: test ECE <= 0.03 and no populated reliability bin (n >= 30) with absolute `accuracy - mean_confidence` > 0.10.
- Accuracy is reported, not an acceptance criterion. Any non-improvement or rejection is reported honestly.

## Exclusion / data quality gate
- CSV must pass `cpe.ingest.load_fixture_csv` against the approved manifest: exact SHA-256, strict headers/rows, UTC kickoff, completed status, non-negative integer goals, unique fixture IDs, zero exclusions expected.
- Any mismatch, exclusion, duplicate or missing expected row count aborts qualification; no score is reported from invalid data.
