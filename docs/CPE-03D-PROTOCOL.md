# CPE-03d Fresh-Holdout Bundesliga Replication Protocol (frozen)

Status: frozen 2027-01-01 before any model scoring on this dataset.

## Purpose and scope
- Fresh unseen data replication of the CPE-03c tuned + temperature-calibrated pipeline on a different top league: German Bundesliga 2010/11-2024/25.
- Dataset: `openfootball/football.json` pinned commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CC0 1.0 Universal; 15 complete seasons, 306 matches per season = **4,590 completed fixtures**.
- Derived CSV `data/raw/openfootball_bundesliga_2010_2025.csv` SHA-256 `22b6f7d0ca9fc5c458ba0d131181cc2ec11eebb0aa28594b560b74547f6c3bb7`; approved manifest pins every source `de.1.json` file SHA-256; zero exclusions required. Local German date/time converted via `Europe/Berlin` to UTC.
- No Bundesliga model metrics were inspected before this protocol was frozen and merged.

## Frozen splits (UTC kickoff boundaries)
- Train: `kickoff < 2020-07-01T00:00:00Z` (10 seasons, expected 3,060).
- Validation: `[2020-07-01, 2023-07-01)` (3 seasons, expected 918).
- Test: `>= 2023-07-01` (2 seasons, expected 612).
- No refit on validation/test; no changes to grids or thresholds after seeing test.

## Frozen pipeline (identical to CPE-03c)
- Frequency baseline `smoothing=1.0`, fit train only.
- Elo tuning grid: `initial_rating=1500`, `home_advantage in {50,65,80}`, `k_factor in {10,20,30,40}`, `draw_base in {0.20,0.24,0.28,0.32}`; train-only fit; select min validation log loss.
- Poisson tuning grid: `smoothing in {0.5,1,2,5,10}`, `max_iter=200`, `tol=1e-9`, `max_goals=10`; train-only fit; select min validation log loss.
- Temperature calibration per selected challenger: `p_i -> p_i**gamma / sum(p_j**gamma)`, `gamma in 0.50..1.50 step 0.05`; select min validation log loss; ties -> smaller gamma.
- Same metrics: multiclass Brier, log loss, accuracy, top-label 10-bin reliability/ECE; 2,000 paired bootstrap Brier difference vs frequency (seed 20270101, positive = model better).

## Confirmation rule
- A challenger **confirms** the pipeline only if on the fresh Bundesliga test split it has lower Brier and lower log loss than frequency, bootstrap 95% CI lower bound > 0, and calibration pass (ECE <= 0.03 and no populated bin n>=30 with |accuracy-mean_confidence| > 0.10).
- Honest failure or partial success is reported; forecasts remain advisory, no betting or operational promotion follows from confirmation alone.
