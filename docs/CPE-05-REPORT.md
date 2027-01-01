# CPE-05 Shadow Ledger Retrospective Simulation

> Retrospective mechanics simulation over an already-observed holdout using the frozen CPE-04 collective pipeline; not a new fresh-performance claim and not prospective evidence. Scores should reproduce the CPE-04c result. Advisory only: no bets, trades, automatic weight promotion or operational decisions.

## Provenance
- Data: commit `968ca0175b30f684414ef1e71b8aafd840823fc4`, CSV SHA-256 `0147ae45cd03939639b2319acd82bdc2563c14e0fb7a6cee948232f1c57322b7`, rows 7196, exclusions 0
- Manifest digest `13ace93162d4b5a10024d7e55e98d48ebe0419ad756f2507367042c7ec3e7b2a`; provenance digest `74aa3839365e7c8f4ed9bad737be69d61fe8b5e73ef9d19b79463f73e4f8839a`
- Splits: train 4416, validation 1666, test 1114

## Selected collective (frozen CPE-04 pipeline)

- elo: {'initial_rating': 1500.0, 'home_advantage': 50.0, 'k_factor': 10.0, 'draw_base': 0.32}
- dixon_coles: {'rho': 0.0, 'half_life_days': 1095, 'smoothing': 2.0, 'max_iter': 200, 'tol': 1e-09, 'max_goals': 10}
- form_logistic: {'l2': 0.1, 'max_iter': 400, 'lr': 0.5}
- Family: linear; weights [0.25, 0.25, 0.5]; gamma 1.00; alpha 0.00; validation log loss 1.0662

## Weight version history

- v0 (parent None, initial): {'elo': 0.25, 'dixon_coles': 0.25, 'form_logistic': 0.5} digest `96e7ffc4bf27d1a8c044ffeecd573b6d68814f7ae97ca003052b9935fb0cf95b`
- Proposals: 0; no automatic promotion

## Counts
- Forecasts 2228, outcomes 1114

## Scores (RESOLVED and LATE only)

| Model | n | Brier | Log loss | Accuracy | ECE | Status counts |
|---|---|---|---|---|---|---|
| collective | 1114 | 0.6418 | 1.0628 | 0.4578 | 0.0272 | {'RESOLVED': 1114, 'LATE': 0, 'UNRESOLVED': 0, 'CANCELLED': 0, 'PENDING': 0} |
| frequency | 1114 | 0.6466 | 1.0697 | 0.4506 | 0.0247 | {'RESOLVED': 1114, 'LATE': 0, 'UNRESOLVED': 0, 'CANCELLED': 0, 'PENDING': 0} |

### Reliability: collective

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.3-0.4 | 88 | 0.3857 | 0.3636 |
| 0.4-0.5 | 937 | 0.4346 | 0.4610 |
| 0.5-0.6 | 88 | 0.5473 | 0.5114 |
| 0.6-0.7 | 1 | 0.6061 | 1.0000 |

### Reliability: frequency

| Bin | n | Mean confidence | Accuracy |
|---|---|---|---|
| 0.4-0.5 | 1114 | 0.4259 | 0.4506 |
