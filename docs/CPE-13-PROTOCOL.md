# CPE-13 Purged Walk-Forward Split Protocol (frozen engineering scope)

Status: frozen 2027-01-02 before any return or race sample index is split. Research tooling only; no trading, orders, broker credentials, data acquisition or investment advice.

## Scope
- Build a Python stdlib-only purged chronological walk-forward index generator for research samples: rolling or expanding training windows, non-overlapping chronological test windows, and a configurable purge gap between every training endpoint and its test window.
- This increment adds index mechanics only. It does not acquire data, implement a strategy, fit a model, run a backtest, connect a broker or place orders.

## Frozen rules
- `walk_forward_splits(n_observations, train_size, test_size, step_size=None, purge=0, expanding=False)`:
  - `n_observations`, `train_size`, `test_size`, `step_size` (default `test_size`) and `purge` are non-bool integers; `n_observations >= 0`, `train_size >= 1`, `test_size >= 1`, `step_size >= test_size` (so test windows never overlap), `purge >= 0`. `expanding` is a bool.
  - If there are too few observations for one fold, return an empty tuple. Otherwise enumerate folds deterministically with test start `test_start = train_size + purge + k * step_size` for `k = 0, 1, 2, ...` while `test_start + test_size <= n_observations`.
  - Each fold returns `(train_indices, test_indices)` as tuples of zero-based integer indices in ascending order. Test indices are `range(test_start, test_start + test_size)`.
  - Rolling mode (`expanding=False`): train indices are `range(test_start - purge - train_size, test_start - purge)` (fixed-length training window ending `purge` observations before the test start).
  - Expanding mode (`expanding=True`): train indices are `range(0, test_start - purge)` (all history before the purge gap).
  - Invariants: train and test indices are disjoint; every training index is strictly before every test index; the gap between the maximum training index and test start is at least `purge` (or training set is empty? train_size >=1 so never empty); test windows are non-overlapping and ordered; indices are in `[0, n_observations)`.
- Validation/errors: invalid types (including bools, strings, floats), negative sizes, zero train/test sizes, `step_size < test_size`, or non-bool `expanding` raise `SplitError`. No network, no randomness, no data access, no mutation of inputs.
- This is a chronological evaluation splitter only: the caller is responsible for fitting any transformation/model only on training indices and for frozen holdout discipline. No automatic model selection, trading, promotion or execution follows from any split.
