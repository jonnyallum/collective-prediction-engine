# CPE-20 Horse-Racing Pilot Data Feasibility and Blocker Note

Date: 2027-01-02. Status: research/readiness only; no racing data acquired, no betting or execution. This is not a scored model report.

## Purpose
Define the minimum data needed to start the CPE-06/CPE-08/CPE-10 racing pilot and record why the pilot has not yet run on real data.

## Minimum viable feed
- GB Flat races, fields 5-16 runners, primary cutoff T-30 minutes before scheduled off; all runner names/IDs, draw, jockey, trainer, weight, official rating, declarations/non-runners, going, distance, class, handicap flag, scheduled off time UTC, race status.
- Same-cutoff market baseline: de-vigged decimal odds or Betfair best-back/lay; no BSP as a feature; BSP only later benchmark.
- Official result settlement: winner and full finishing order, dead heats, amended result, reduction factors, abandonment/rescheduling; event time and ingest/knowledge time in UTC; source version/digest.
- Licence allowing research use and local storage; no scraping where terms prohibit; raw third-party data not redistributed in the repository.

## Sources checked on 2027-01-02
- **The Racing API:** Free plan gives basic daily racecards/results but no odds, requires account subscription and HTTP Basic Auth credentials; `GET https://api.theracingapi.com/v1/racecards/free` without credentials returned HTTP 401. Standard (£59.99/month, UK/IRE bookmaker odds) and Pro (£99.99/month, future cards + full odds change history) exceed the current £20/day spending authority without a budget decision. Terms forbid resale; built from public sources, not official raceday feeds; PIT timestamp integrity must be audited.
- **Betfair Historical Data / API:** historical BASIC/ADVANCED/PRO terms require a registered Betfair account; live personal API key costs £499 + KYC. No anonymous data feed found in `betfair/historicdata` GitHub (MIT code only, no data).
- **BHA / Weatherbys / RDC:** official results/ratings and racecard data exist, but BHA terms restrict commercial/scraping use; Weatherbys/RDC are B2B licensed, no affordable self-serve feed found.
- **Racing Post / Timeform / At The Races:** consumer terms forbid reproduction/deep-linking/scraping; commercial APIs priced on application. Do not scrape.
- **GitHub open-data candidates reviewed:** `adamcorren/horse_racing_data_analyzer` is MIT code but README states the data belongs to Sporting Life/Timeform/Betfair and includes only one sample daily file (2023-07-01), not a reusable licensed panel; `eprochasson/horserace_data` has no licence (avoid); `openclosed-dev/raceform-database` is Apache-2.0 importer for an external Kaggle dataset requiring Kaggle access/licence review; `Ayoung-14/horse-racing-prediction-model` and `gmalbert/horse-racing-predictions` have no repo licence; `robinhowlett/rpscrape` and similar scrapers target restricted sites. No clean, maintained, licensed UK runner-level dataset with odds was found in the public GitHub search.

## Precise blocker
Real racing pilot data needs either:
1. a free The Racing API account (cards/results only; odds would still be missing), or a Standard/Pro subscription approved within the daily/total budget, and/or
2. a registered Betfair account for historical odds/BSP and live API access, or
3. another licensed time-stamped feed supplied by Jonny.

No account credentials are present in the workspace and no paid subscription has been purchased. CPE racing code (CPE-06 contracts/scoring, CPE-08 market/model pooling, CPE-10 shadow ledger) is ready and tested but deliberately not fed synthetic or unlicensed data.

## Next steps once access exists
- Store raw snapshots by path/hash outside git; normalise with exact timezone/cutoff/runner IDs; record licence/source version.
- Run a pre-registered GB Flat T-30m shadow pilot through CPE-10 ledger with market baseline and score against de-vigged market; NO-GO is valid.
